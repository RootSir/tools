#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
期权监控 Web 服务器
基于 Flask 提供 API 接口，供前端调用
"""

import json
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional, List, Dict, Tuple
from flask import Flask, jsonify, request, render_template_string
from flask_cors import CORS
import pandas as pd
import futu as ft

app = Flask(__name__)
CORS(app)  # 允许跨域请求

NY_TZ = ZoneInfo("America/New_York")

# 全局缓存上一次的 OI 数据
previous_oi_cache = {}

# ---------------- 工具函数（从原脚本复制） ----------------
def get_today_expiry(quote_ctx: ft.OpenQuoteContext, underlying_code: str) -> Optional[str]:
    """找到 0DTE 或最近未来到期日"""
    ret, df = quote_ctx.get_option_expiration_date(underlying_code)
    if ret != ft.RET_OK or df is None or df.empty:
        print("❌ get_option_expiration_date failed:", df)
        return None

    # 1. 今天到期
    today_rows = df[df["option_expiry_date_distance"] == 0]
    if not today_rows.empty:
        return today_rows["strike_time"].iloc[0]

    # 2. 最近未来到期
    future_rows = df[df["option_expiry_date_distance"] >= 0]
    if not future_rows.empty:
        idx = future_rows["option_expiry_date_distance"].idxmin()
        return df.loc[idx, "strike_time"]

    # 3. 绝对最近
    idx = df["option_expiry_date_distance"].abs().idxmin()
    return df.loc[idx, "strike_time"]


def detect_dir(opt_type) -> str:
    """统一期权方向为 'C' / 'P' / '?'"""
    if opt_type is None:
        return "?"
    s = str(opt_type).upper()
    if "CALL" in s or "购" in s:
        return "C"
    if "PUT" in s or "沽" in s:
        return "P"
    return "?"


def batched_snapshot(ctx: ft.OpenQuoteContext, codes: List[str], max_batch: int = 400) -> pd.DataFrame:
    """分批调用 get_market_snapshot"""
    all_df = []
    for i in range(0, len(codes), max_batch):
        batch = codes[i: i + max_batch]
        ret, df = ctx.get_market_snapshot(batch)
        if ret == ft.RET_OK and df is not None and not df.empty:
            all_df.append(df)
    if not all_df:
        return pd.DataFrame()
    return pd.concat(all_df, ignore_index=True)


def estimate_underlying_from_options(df: pd.DataFrame) -> Optional[float]:
    """用 C/P 价格最接近的一档行权价当作"ATM 价格"（underlying_est）"""
    tmp = df[df["last"] > 0][["strike", "dir", "last"]]
    if tmp.empty:
        return None

    grouped = tmp.groupby(["strike", "dir"])["last"].max().reset_index()
    pivot = grouped.pivot(index="strike", columns="dir", values="last")

    if "C" not in pivot.columns or "P" not in pivot.columns:
        return None

    pivot = pivot.dropna(subset=["C", "P"])
    if pivot.empty:
        return None

    pivot["diff"] = (pivot["C"] - pivot["P"]).abs()
    best_strike = pivot["diff"].idxmin()

    try:
        return float(best_strike)
    except Exception:
        return None


def get_strikes_around_atm(
    df: pd.DataFrame, 
    underlying_est: Optional[float], 
    num_above: int = 10, 
    num_below: int = 10
) -> Tuple[List[float], Optional[float]]:
    """获取 ATM 附近的行权价"""
    if underlying_est is None or df.empty:
        return [], None

    strikes = sorted(df["strike"].dropna().unique())
    if not strikes:
        return [], None

    atm_strike = float(min(strikes, key=lambda x: abs(x - underlying_est)))

    above = [s for s in strikes if s > atm_strike]
    below = [s for s in strikes if s < atm_strike]

    above_sel = above[:num_above]
    below_sel = list(reversed(below))[:num_below]

    combined = above_sel + [atm_strike] + below_sel
    combined_sorted = sorted(set(combined), reverse=True)

    return combined_sorted, atm_strike


# ---------------- API 接口 ----------------

@app.route('/api/expiry_dates', methods=['POST'])
def get_expiry_dates():
    """获取可用的到期日列表"""
    try:
        data = request.get_json()
        underlying_code = data.get('underlying_code', 'US..SPX')
        host = data.get('host', '127.0.0.1')
        port = int(data.get('port', 11111))
        
        # 连接 OpenD
        quote_ctx = ft.OpenQuoteContext(host=host, port=port)
        
        try:
            ret, df = quote_ctx.get_option_expiration_date(underlying_code)
            if ret != ft.RET_OK or df is None or df.empty:
                return jsonify({'error': '无法获取到期日列表'}), 400
            
            # 按距离排序，越近的排越前
            df_sorted = df.sort_values('option_expiry_date_distance')
            
            expiry_list = []
            for _, row in df_sorted.iterrows():
                distance = int(row['option_expiry_date_distance'])
                label = row['strike_time']
                
                # 添加标签
                if distance == 0:
                    label_text = f"{label} (0DTE - 今日到期)"
                elif distance == 1:
                    label_text = f"{label} (1DTE)"
                elif distance <= 7:
                    label_text = f"{label} ({distance}DTE)"
                elif distance <= 30:
                    label_text = f"{label} ({distance}天)"
                else:
                    label_text = f"{label} ({distance}天)"
                
                expiry_list.append({
                    'value': row['strike_time'],
                    'label': label_text,
                    'distance': distance,
                    'isToday': distance == 0,
                    'isWeekly': distance <= 7,
                    'isMonthly': distance > 7 and distance <= 30
                })
            
            return jsonify({
                'success': True,
                'expiries': expiry_list
            })
            
        finally:
            quote_ctx.close()
            
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/option_data', methods=['POST'])
def get_option_data():
    """获取期权数据的 API 接口"""
    try:
        data = request.get_json()
        underlying_code = data.get('underlying_code', 'US..SPX')
        host = data.get('host', '127.0.0.1')
        port = int(data.get('port', 11111))
        expiry = data.get('expiry', None)  # 新增：接收指定的到期日
        
        # 连接 OpenD
        quote_ctx = ft.OpenQuoteContext(host=host, port=port)
        
        try:
            # 如果没有指定到期日，使用自动选择逻辑
            if not expiry:
                expiry = get_today_expiry(quote_ctx, underlying_code)
                if not expiry:
                    return jsonify({'error': '无法获取到期日'}), 400
            
            # 获取期权链
            ret, chain = quote_ctx.get_option_chain(
                underlying_code, 
                start=expiry, 
                end=expiry
            )
            if ret != ft.RET_OK or chain is None or chain.empty:
                return jsonify({'error': f'无法获取 {expiry} 的期权链'}), 400
            
            chain = chain[["code", "strike_price", "option_type"]]
            codes = sorted(chain["code"].tolist())
            
            # 获取快照
            snap = batched_snapshot(quote_ctx, codes)
            if snap is None or snap.empty:
                return jsonify({'error': '无法获取市场快照'}), 400
            
            # 处理数据
            snap = snap[
                [
                    "code",
                    "last_price",
                    "avg_price",
                    "option_open_interest",
                    "option_type",
                    "option_strike_price",
                ]
            ]
            
            df = chain.merge(snap, on="code", how="left", suffixes=("_c", "_s"))
            
            # 处理字段
            df["strike"] = pd.to_numeric(
                df["option_strike_price"].fillna(df["strike_price"]),
                errors="coerce",
            ).fillna(0.0)
            
            def _dir_row(r):
                if pd.notna(r["option_type_s"]):
                    return detect_dir(r["option_type_s"])
                return detect_dir(r["option_type_c"])
            
            df["dir"] = df.apply(_dir_row, axis=1)
            df["oi"] = pd.to_numeric(df["option_open_interest"], errors="coerce").fillna(0).astype(int)
            df["last"] = pd.to_numeric(df["last_price"], errors="coerce").fillna(0.0)
            df["avg"] = pd.to_numeric(df["avg_price"], errors="coerce").fillna(0.0)
            
            # 只保留 OI > 0
            df = df[df["oi"] > 0]
            
            if df.empty:
                return jsonify({'error': '没有有效的期权数据'}), 400
            
            # 估算 ATM
            underlying_est = estimate_underlying_from_options(df)
            strikes_around, atm_strike = get_strikes_around_atm(df, underlying_est)
            
            # 准备返回数据
            df_filtered = df[df["strike"].isin(strikes_around)]
            
            # 分离 Call 和 Put
            call_data = []
            put_data = []
            
            # 获取缓存的上一次 OI
            cache_key = f"{underlying_code}_{expiry}"
            prev_oi = previous_oi_cache.get(cache_key, {})
            new_oi = {}
            
            for _, row in df_filtered.iterrows():
                option_info = {
                    'code': row['code'],
                    'strike': float(row['strike']),
                    'oi': int(row['oi']),
                    'last': float(row['last']),
                    'avg': float(row['avg']),
                    'dir': row['dir']
                }
                
                # 计算 OI 变化
                prev = prev_oi.get(row['code'], 0)
                option_info['delta'] = int(row['oi']) - prev
                new_oi[row['code']] = int(row['oi'])
                
                if row['dir'] == 'C':
                    call_data.append(option_info)
                elif row['dir'] == 'P':
                    put_data.append(option_info)
            
            # 更新缓存
            previous_oi_cache[cache_key] = new_oi
            
            # 计算净持仓（包含价格信息）
            net_data = []
            for strike in strikes_around:
                strike_df = df_filtered[df_filtered["strike"] == strike]
                
                # Call 数据
                call_rows = strike_df[strike_df["dir"] == "C"]
                call_oi = int(call_rows["oi"].sum()) if not call_rows.empty else 0
                call_last = float(call_rows["last"].mean()) if not call_rows.empty else 0
                call_avg = float(call_rows["avg"].mean()) if not call_rows.empty else 0
                
                # Put 数据
                put_rows = strike_df[strike_df["dir"] == "P"]
                put_oi = int(put_rows["oi"].sum()) if not put_rows.empty else 0
                put_last = float(put_rows["last"].mean()) if not put_rows.empty else 0
                put_avg = float(put_rows["avg"].mean()) if not put_rows.empty else 0
                
                net_oi = call_oi - put_oi
                
                net_data.append({
                    'strike': float(strike),
                    'callOI': call_oi,
                    'putOI': put_oi,
                    'netOI': abs(net_oi),
                    'direction': 'C' if net_oi > 0 else 'P' if net_oi < 0 else '-',
                    'callLast': call_last,
                    'callAvg': call_avg,
                    'putLast': put_last,
                    'putAvg': put_avg
                })
            
            result = {
                'success': True,
                'data': {
                    'expiry': expiry,
                    'atmStrike': float(atm_strike) if atm_strike else None,
                    'atmPrice': float(underlying_est) if underlying_est else None,
                    'callOptions': call_data,
                    'putOptions': put_data,
                    'netPositions': net_data,
                    'strikes': strikes_around,
                    'updateTime': datetime.now().isoformat()
                }
            }
            
            return jsonify(result)
            
        finally:
            quote_ctx.close()
            
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/')
def index():
    """返回前端页面"""
    return render_template_string(HTML_TEMPLATE)


# HTML 模板
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>期权链实时监控</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%);
            min-height: 100vh;
            color: #2d3748;
            padding: 8px;
            position: relative;
            overflow-x: hidden;
        }

        /* 动态背景效果 */
        body::before {
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: 
                radial-gradient(ellipse at top left, rgba(59, 130, 246, 0.08) 0%, transparent 50%),
                radial-gradient(ellipse at bottom right, rgba(16, 185, 129, 0.08) 0%, transparent 50%),
                radial-gradient(ellipse at center, rgba(139, 92, 246, 0.05) 0%, transparent 60%);
            pointer-events: none;
            z-index: 0;
        }

        .container {
            max-width: 1800px;
            margin: 0 auto;
            padding: 0 8px;
            position: relative;
            z-index: 1;
        }

        .header {
            background: white;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 16px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1), 0 1px 2px rgba(0, 0, 0, 0.06);
            border: 1px solid rgba(0, 0, 0, 0.05);
        }

        .title {
            font-size: 24px;
            font-weight: 700;
            background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .title::before {
            content: "⚡";
            font-size: 28px;
            -webkit-text-fill-color: initial;
            animation: pulse-glow 2s ease-in-out infinite;
        }

        @keyframes pulse-glow {
            0%, 100% { filter: brightness(1) drop-shadow(0 0 4px rgba(59, 130, 246, 0.4)); }
            50% { filter: brightness(1.2) drop-shadow(0 0 8px rgba(59, 130, 246, 0.6)); }
        }

        .controls {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            align-items: flex-end;
        }

        .control-group {
            display: flex;
            flex-direction: column;
            gap: 6px;
            flex: 0 0 auto;
        }

        .control-group label {
            font-size: 11px;
            text-transform: uppercase;
            color: #718096;
            letter-spacing: 0.5px;
            font-weight: 600;
        }

        .control-group input,
        .control-group select {
            background: white;
            border: 1px solid #e2e8f0;
            color: #2d3748;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 13px;
            transition: all 0.3s;
        }

        .control-group input:hover,
        .control-group select:hover {
            border-color: #cbd5e0;
        }

        .control-group input:focus,
        .control-group select:focus {
            outline: none;
            border-color: #3b82f6;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
        }

        .btn {
            background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
            color: white;
            border: none;
            padding: 9px 20px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            box-shadow: 0 2px 4px rgba(59, 130, 246, 0.2);
        }

        .btn:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 8px rgba(59, 130, 246, 0.3);
        }

        .btn.stop {
            background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        }

        .btn.secondary {
            background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
        }

        .info-bar {
            display: flex;
            gap: 20px;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid #e2e8f0;
            flex-wrap: wrap;
        }

        .info-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .info-label {
            color: #718096;
            font-size: 12px;
            font-weight: 500;
        }

        .info-value {
            color: #3b82f6;
            font-weight: 700;
            font-size: 14px;
        }

        .status {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            background: #f7fafc;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            border: 1px solid #e2e8f0;
        }

        .status.active {
            background: #f0fdf4;
            color: #10b981;
            border-color: #10b981;
        }

        .pulse {
            width: 6px;
            height: 6px;
            background: currentColor;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.2); opacity: 0.7; }
        }

        .content-wrapper {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        /* 净持仓置顶 */
        .net-section {
            order: -1;
        }

        /* Call/Put 并排显示容器 */
        .options-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            align-items: start;
        }

        .card {
            background: white;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1), 0 1px 2px rgba(0, 0, 0, 0.06);
            transition: all 0.3s;
            border: 1px solid rgba(0, 0, 0, 0.05);
        }

        .card:hover {
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1), 0 2px 4px rgba(0, 0, 0, 0.06);
        }

        .card-header {
            padding: 12px 16px;
            background: #f8fafc;
            border-bottom: 1px solid #e2e8f0;
        }

        .card-title {
            font-size: 15px;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 8px;
            letter-spacing: 0.3px;
        }

        .card-title.call {
            color: #10b981;
        }

        .card-title.put {
            color: #ef4444;
        }

        .card-title.net {
            background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
        }

        thead {
            background: #f8fafc;
        }

        th {
            padding: 10px 12px;
            text-align: left;
            font-weight: 600;
            color: #4a5568;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
            border-bottom: 1px solid #e2e8f0;
        }

        td {
            padding: 8px 12px;
            border-bottom: 1px solid #f1f5f9;
            font-size: 12px;
            vertical-align: middle;
            height: 40px;
            color: #2d3748;
        }

        tbody tr {
            transition: all 0.2s;
        }

        tbody tr:hover {
            background: #f8fafc;
        }

        .atm-row {
            background: linear-gradient(90deg, 
                rgba(59, 130, 246, 0.08) 0%, 
                rgba(16, 185, 129, 0.08) 100%) !important;
            position: relative;
        }

        .atm-badge {
            display: inline-block;
            padding: 2px 6px;
            background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
            color: white;
            border-radius: 4px;
            font-size: 9px;
            font-weight: 700;
            text-transform: uppercase;
            margin-left: 6px;
            letter-spacing: 0.5px;
            vertical-align: middle;
        }

        .atm-row td {
            color: #1e40af;
            font-weight: 600;
        }

        /* 持仓量条形图 */
        .oi-bar-container {
            width: 80px;
            height: 16px;
            background: #f1f5f9;
            border-radius: 8px;
            overflow: hidden;
            position: relative;
            border: 1px solid #e2e8f0;
        }

        .oi-bar {
            height: 100%;
            transition: width 0.5s ease;
            border-radius: 7px;
            position: relative;
            overflow: hidden;
        }

        .oi-bar::after {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(90deg, 
                rgba(255, 255, 255, 0) 0%,
                rgba(255, 255, 255, 0.3) 50%,
                rgba(255, 255, 255, 0) 100%);
            animation: shimmer 2s infinite;
        }

        @keyframes shimmer {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(100%); }
        }

        .oi-bar.call {
            background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
        }

        .oi-bar.put {
            background: linear-gradient(90deg, #ef4444 0%, #f87171 100%);
        }

        .oi-bar.net {
            background: linear-gradient(90deg, #3b82f6 0%, #60a5fa 100%);
        }

        /* 价格显示优化 - 并排显示 */
        .price-cell {
            display: flex;
            align-items: center;
            gap: 8px;
            height: 24px;
        }

        .price-item {
            display: flex;
            align-items: center;
            gap: 4px;
        }

        .price-label {
            font-size: 10px;
            color: #94a3b8;
            font-weight: 500;
        }

        .price-value {
            font-weight: 600;
            font-size: 12px;
        }

        /* 价格高亮效果 */
        .price-highlight {
            background: linear-gradient(135deg, 
                rgba(250, 204, 21, 0.1) 0%, 
                rgba(251, 191, 36, 0.1) 100%);
            padding: 2px 6px;
            border-radius: 4px;
            border: 1px solid rgba(250, 204, 21, 0.3);
        }

        .price-highlight .price-value {
            color: #d97706;
        }

        .price-icon {
            font-size: 10px;
        }

        /* Delta 变化显示 */
        .delta-positive {
            color: #10b981;
            font-weight: 700;
        }

        .delta-negative {
            color: #ef4444;
            font-weight: 700;
        }

        .delta-zero {
            color: #94a3b8;
        }

        /* 净方向标签 */
        .net-direction {
            display: inline-flex;
            align-items: center;
            padding: 3px 8px;
            border-radius: 6px;
            font-weight: 700;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .net-direction.call {
            background: #f0fdf4;
            color: #10b981;
            border: 1px solid #10b981;
        }

        .net-direction.put {
            background: #fef2f2;
            color: #ef4444;
            border: 1px solid #ef4444;
        }

        .net-direction.neutral {
            background: #f8fafc;
            color: #94a3b8;
            border: 1px solid #cbd5e0;
        }

        /* 统计栏 */
        .stats-footer {
            padding: 10px 16px;
            background: #f8fafc;
            border-top: 1px solid #e2e8f0;
            display: flex;
            justify-content: space-between;
            font-size: 12px;
        }

        .stat-item {
            display: flex;
            gap: 6px;
            align-items: center;
        }

        .stat-label {
            color: #718096;
            font-weight: 500;
        }

        .stat-value {
            font-weight: 700;
            color: #2d3748;
        }

        /* 到期日标签 */
        .expiry-badge {
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 10px;
            margin-left: 6px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .expiry-badge.today {
            background: #fef2f2;
            color: #ef4444;
            border: 1px solid #ef4444;
            animation: blink 2s infinite;
        }

        @keyframes blink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.6; }
        }

        /* 加载动画 */
        .loading {
            text-align: center;
            padding: 60px 20px;
            color: #718096;
        }

        .spinner {
            border: 3px solid #e2e8f0;
            border-top-color: #3b82f6;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* 错误消息 */
        .error-message {
            background: #fef2f2;
            border: 1px solid #ef4444;
            color: #dc2626;
            padding: 16px;
            border-radius: 8px;
            margin-top: 20px;
            font-weight: 500;
        }

        /* 响应式布局 */
        @media (max-width: 1200px) {
            .options-container {
                grid-template-columns: 1fr;
                gap: 12px;
            }
        }

        @media (max-width: 768px) {
            .container {
                padding: 0 4px;
            }
            
            .header {
                padding: 12px;
            }
            
            .title {
                font-size: 18px;
            }
            
            .controls {
                gap: 8px;
            }
            
            th, td {
                padding: 6px 8px;
                font-size: 11px;
            }
            
            .oi-bar-container {
                width: 60px;
                height: 12px;
            }
        }

        /* 滚动条美化 */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: #f1f5f9;
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb {
            background: linear-gradient(180deg, #cbd5e0 0%, #94a3b8 100%);
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(180deg, #94a3b8 0%, #64748b 100%);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1 class="title">期权链实时监控系统</h1>
            
            <div class="controls">
                <div class="control-group">
                    <label>标的代码</label>
                    <input type="text" id="underlyingCode" value="US..SPX" placeholder="例如: US..SPX">
                </div>
                
                <div class="control-group">
                    <label>服务器地址</label>
                    <input type="text" id="serverHost" value="127.0.0.1" placeholder="OpenD服务器">
                </div>
                
                <div class="control-group">
                    <label>端口</label>
                    <input type="number" id="serverPort" value="11111" placeholder="端口">
                </div>
                
                <div class="control-group">
                    <label>到期日选择</label>
                    <select id="expirySelect">
                        <option value="">自动(0DTE/最近)</option>
                    </select>
                </div>
                
                <div class="control-group">
                    <label>刷新间隔</label>
                    <input type="number" id="refreshInterval" value="120" min="10" placeholder="秒">
                </div>
                
                <button class="btn secondary" id="loadExpiriesBtn" onclick="loadExpiries()">获取到期日</button>
                <button class="btn" id="startBtn" onclick="toggleMonitoring()">开始监控</button>
            </div>
            
            <div class="info-bar">
                <div class="info-item">
                    <span class="info-label">状态:</span>
                    <span class="status" id="status">
                        <span class="pulse"></span>
                        <span>未连接</span>
                    </span>
                </div>
                <div class="info-item">
                    <span class="info-label">到期日:</span>
                    <span class="info-value" id="expiryDate">-</span>
                </div>
                <div class="info-item">
                    <span class="info-label">ATM:</span>
                    <span class="info-value" id="atmPrice">-</span>
                </div>
                <div class="info-item">
                    <span class="info-label">更新:</span>
                    <span class="info-value" id="updateTime">-</span>
                </div>
                <div class="info-item">
                    <span class="info-label">倒计时:</span>
                    <span class="info-value" id="countdown">-</span>
                </div>
            </div>
        </div>

        <div id="content">
            <div class="loading">
                <div class="spinner"></div>
                <p>请配置参数并点击"开始监控"</p>
            </div>
        </div>
    </div>

    <script>
        let monitoring = false;
        let refreshTimer = null;
        let countdownTimer = null;
        let selectedExpiry = null;

        // 页面加载时自动获取到期日
        window.onload = function() {
            const underlyingCode = document.getElementById('underlyingCode').value;
            const serverHost = document.getElementById('serverHost').value;
            const serverPort = document.getElementById('serverPort').value;
            
            if (underlyingCode && serverHost && serverPort) {
                loadExpiries();
            }
        };

        // 标的代码改变时重新加载到期日
        document.getElementById('underlyingCode').addEventListener('change', function() {
            if (!monitoring) {
                loadExpiries();
            }
        });

        async function loadExpiries() {
            const underlyingCode = document.getElementById('underlyingCode').value;
            const serverHost = document.getElementById('serverHost').value;
            const serverPort = document.getElementById('serverPort').value;

            if (!underlyingCode || !serverHost || !serverPort) {
                alert('请先填写标的代码和服务器信息');
                return;
            }

            const loadBtn = document.getElementById('loadExpiriesBtn');
            const select = document.getElementById('expirySelect');
            
            loadBtn.disabled = true;
            loadBtn.textContent = '加载中...';

            try {
                const response = await fetch('/api/expiry_dates', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        underlying_code: underlyingCode,
                        host: serverHost,
                        port: serverPort
                    })
                });

                if (!response.ok) {
                    throw new Error('获取到期日失败');
                }

                const result = await response.json();
                
                if (result.success && result.expiries) {
                    // 清空现有选项
                    select.innerHTML = '<option value="">自动(0DTE/最近)</option>';
                    
                    result.expiries.forEach(expiry => {
                        const option = document.createElement('option');
                        option.value = expiry.value;
                        option.textContent = expiry.label;
                        
                        if (expiry.isToday) {
                            option.style.color = '#ef4444';
                            option.style.fontWeight = 'bold';
                        } else if (expiry.isWeekly) {
                            option.style.color = '#d97706';
                        } else if (expiry.isMonthly) {
                            option.style.color = '#3b82f6';
                        }
                        
                        select.appendChild(option);
                    });
                    
                    loadBtn.textContent = `${result.expiries.length}个到期日`;
                    setTimeout(() => {
                        loadBtn.textContent = '获取到期日';
                    }, 2000);
                } else {
                    throw new Error(result.error || '获取到期日失败');
                }
            } catch (error) {
                console.error('加载到期日失败:', error);
                alert('获取到期日失败: ' + error.message);
                loadBtn.textContent = '获取到期日';
            } finally {
                loadBtn.disabled = false;
            }
        }

        function toggleMonitoring() {
            if (monitoring) {
                stopMonitoring();
            } else {
                startMonitoring();
            }
        }

        function startMonitoring() {
            const underlyingCode = document.getElementById('underlyingCode').value;
            const serverHost = document.getElementById('serverHost').value;
            const serverPort = document.getElementById('serverPort').value;
            const refreshInterval = parseInt(document.getElementById('refreshInterval').value);

            if (!underlyingCode || !serverHost || !serverPort || !refreshInterval) {
                alert('请填写所有必要参数');
                return;
            }

            selectedExpiry = document.getElementById('expirySelect').value;

            monitoring = true;
            const btn = document.getElementById('startBtn');
            btn.textContent = '停止监控';
            btn.classList.add('stop');
            
            document.getElementById('underlyingCode').disabled = true;
            document.getElementById('serverHost').disabled = true;
            document.getElementById('serverPort').disabled = true;
            document.getElementById('refreshInterval').disabled = true;
            document.getElementById('expirySelect').disabled = true;
            document.getElementById('loadExpiriesBtn').disabled = true;

            updateStatus('active', '监控中');
            
            fetchData();
            refreshTimer = setInterval(fetchData, refreshInterval * 1000);
            startCountdown(refreshInterval);
        }

        function stopMonitoring() {
            monitoring = false;
            const btn = document.getElementById('startBtn');
            btn.textContent = '开始监控';
            btn.classList.remove('stop');
            
            document.getElementById('underlyingCode').disabled = false;
            document.getElementById('serverHost').disabled = false;
            document.getElementById('serverPort').disabled = false;
            document.getElementById('refreshInterval').disabled = false;
            document.getElementById('expirySelect').disabled = false;
            document.getElementById('loadExpiriesBtn').disabled = false;

            updateStatus('', '未连接');
            
            if (refreshTimer) {
                clearInterval(refreshTimer);
                refreshTimer = null;
            }
            
            if (countdownTimer) {
                clearInterval(countdownTimer);
                countdownTimer = null;
            }
            
            document.getElementById('countdown').textContent = '-';
        }

        function startCountdown(seconds) {
            let remaining = seconds;
            
            if (countdownTimer) {
                clearInterval(countdownTimer);
            }
            
            countdownTimer = setInterval(() => {
                remaining--;
                if (remaining >= 0) {
                    document.getElementById('countdown').textContent = remaining + 's';
                } else {
                    remaining = seconds;
                }
            }, 1000);
        }

        function updateStatus(className, text) {
            const status = document.getElementById('status');
            status.className = 'status ' + className;
            status.innerHTML = '<span class="pulse"></span><span>' + text + '</span>';
        }

        async function fetchData() {
            const underlyingCode = document.getElementById('underlyingCode').value;
            const serverHost = document.getElementById('serverHost').value;
            const serverPort = document.getElementById('serverPort').value;
            
            document.getElementById('content').innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>正在获取数据...</p>
                </div>
            `;

            try {
                const requestBody = {
                    underlying_code: underlyingCode,
                    host: serverHost,
                    port: serverPort
                };
                
                if (selectedExpiry) {
                    requestBody.expiry = selectedExpiry;
                }

                const response = await fetch('/api/option_data', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(requestBody)
                });

                if (!response.ok) {
                    throw new Error('服务器响应错误');
                }

                const result = await response.json();
                
                if (result.success) {
                    displayData(result.data);
                    updateStatus('active', '监控中');
                } else {
                    throw new Error(result.error || '获取数据失败');
                }
            } catch (error) {
                console.error('获取数据失败:', error);
                updateStatus('error', '连接失败');
                document.getElementById('content').innerHTML = `
                    <div class="error-message">
                        <strong>错误:</strong> ${error.message || '无法获取期权数据'}
                    </div>
                `;
            }
        }

        function displayData(data) {
            // 显示到期日
            const expiryText = data.expiry;
            let expiryBadge = '';
            
            const today = new Date().toISOString().split('T')[0];
            if (data.expiry && data.expiry.startsWith(today)) {
                expiryBadge = '<span class="expiry-badge today">0DTE</span>';
            }
            
            document.getElementById('expiryDate').innerHTML = expiryText + expiryBadge;
            document.getElementById('atmPrice').textContent = data.atmPrice ? data.atmPrice.toFixed(2) : '-';
            document.getElementById('updateTime').textContent = new Date().toLocaleTimeString('zh-CN', { hour12: false });
            
            let content = '<div class="content-wrapper">';
            
            // 净持仓分析放在最上面
            content += '<div class="net-section">';
            content += buildNetTable(data);
            content += '</div>';
            
            // Call 和 Put 期权链并排显示
            content += '<div class="options-container">';
            content += buildOptionTable('CALL', data.callOptions, data.atmStrike, 'call');
            content += buildOptionTable('PUT', data.putOptions, data.atmStrike, 'put');
            content += '</div>';
            
            content += '</div>';
            
            document.getElementById('content').innerHTML = content;
        }

        function buildOptionTable(title, options, atmStrike, type) {
            if (!options || options.length === 0) {
                return `
                    <div class="card">
                        <div class="card-header">
                            <h3 class="card-title ${type}">
                                ${type === 'call' ? '📈' : '📉'} ${title} 期权
                            </h3>
                        </div>
                        <div class="card-body">
                            <p style="padding: 20px; text-align: center; color: #718096;">暂无数据</p>
                        </div>
                    </div>
                `;
            }

            let totalOI = 0;
            let totalDelta = 0;
            const maxOI = Math.max(...options.map(o => o.oi));
            
            let html = `
                <div class="card">
                    <div class="card-header">
                        <h3 class="card-title ${type}">
                            ${type === 'call' ? '📈' : '📉'} ${title} 期权
                        </h3>
                    </div>
                    <div class="card-body">
                        <table>
                            <thead>
                                <tr>
                                    <th>行权价</th>
                                    <th>持仓量</th>
                                    <th>变化</th>
                                    <th>最新/均价</th>
                                    <th>分布</th>
                                </tr>
                            </thead>
                            <tbody>
            `;
            
            options.sort((a, b) => b.strike - a.strike);
            
            options.forEach(opt => {
                totalOI += opt.oi;
                totalDelta += (opt.delta || 0);
                
                const isATM = atmStrike && Math.abs(opt.strike - atmStrike) < 0.1;
                const barWidth = maxOI > 0 ? (opt.oi / maxOI) * 100 : 0;
                const delta = opt.delta || 0;
                
                // 判断价格是否需要高亮
                const highlight = opt.avg > 0 && opt.last > opt.avg;
                
                // 价格并排显示
                let priceDisplay = '<div class="price-cell">';
                
                if (highlight) {
                    priceDisplay += `
                        <div class="price-item price-highlight">
                            <span class="price-icon">🔥</span>
                            <span class="price-value">${opt.last.toFixed(2)}</span>
                        </div>
                    `;
                } else {
                    priceDisplay += `
                        <div class="price-item">
                            <span class="price-value">${opt.last.toFixed(2)}</span>
                        </div>
                    `;
                }
                
                priceDisplay += `
                    <span style="color: #cbd5e0;">/</span>
                    <div class="price-item">
                        <span class="price-value" style="color: #94a3b8;">${opt.avg.toFixed(2)}</span>
                    </div>
                </div>`;
                
                // 添加ATM标记
                let strikeDisplay = `<strong>${opt.strike.toFixed(2)}</strong>`;
                if (isATM) {
                    strikeDisplay += '<span class="atm-badge">ATM</span>';
                }
                
                html += `
                    <tr class="${isATM ? 'atm-row' : ''}" title="${opt.code}">
                        <td>${strikeDisplay}</td>
                        <td>${opt.oi.toLocaleString()}</td>
                        <td class="${delta > 0 ? 'delta-positive' : delta < 0 ? 'delta-negative' : 'delta-zero'}">
                            ${delta > 0 ? '+' : ''}${delta.toLocaleString()}
                        </td>
                        <td>${priceDisplay}</td>
                        <td>
                            <div class="oi-bar-container">
                                <div class="oi-bar ${type}" style="width: ${barWidth}%;"></div>
                            </div>
                        </td>
                    </tr>
                `;
            });
            
            html += `
                            </tbody>
                        </table>
                    </div>
                    <div class="stats-footer">
                        <div class="stat-item">
                            <span class="stat-label">总持仓:</span>
                            <span class="stat-value">${totalOI.toLocaleString()}</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">总变化:</span>
                            <span class="stat-value ${totalDelta > 0 ? 'delta-positive' : totalDelta < 0 ? 'delta-negative' : ''}">
                                ${totalDelta > 0 ? '+' : ''}${totalDelta.toLocaleString()}
                            </span>
                        </div>
                    </div>
                </div>
            `;
            
            return html;
        }

        function buildNetTable(data) {
            if (!data.netPositions || data.netPositions.length === 0) {
                return '';
            }

            const maxNet = Math.max(...data.netPositions.map(d => d.netOI));
            
            let html = `
                <div class="card">
                    <div class="card-header">
                        <h3 class="card-title net">
                            ⚡ 净持仓分析 (Call - Put)
                        </h3>
                    </div>
                    <div class="card-body">
                        <table>
                            <thead>
                                <tr>
                                    <th>行权价</th>
                                    <th>Call OI</th>
                                    <th>Put OI</th>
                                    <th>净持仓</th>
                                    <th>方向</th>
                                    <th>价格信号</th>
                                    <th>净分布</th>
                                </tr>
                            </thead>
                            <tbody>
            `;
            
            data.netPositions.sort((a, b) => b.strike - a.strike);
            
            data.netPositions.forEach(item => {
                const isATM = data.atmStrike && Math.abs(item.strike - data.atmStrike) < 0.1;
                const barWidth = maxNet > 0 ? (item.netOI / maxNet) * 100 : 0;
                
                let dirClass = 'neutral';
                let dirText = '-';
                if (item.direction === 'C') {
                    dirClass = 'call';
                    dirText = 'CALL';
                } else if (item.direction === 'P') {
                    dirClass = 'put';
                    dirText = 'PUT';
                }
                
                // 价格并排显示逻辑
                let priceDisplay = '-';
                if (item.direction === 'C' && (item.callLast > 0 || item.callAvg > 0)) {
                    const highlight = item.callAvg > 0 && item.callLast > item.callAvg;
                    const lastStr = item.callLast > 0 ? item.callLast.toFixed(2) : '-';
                    const avgStr = item.callAvg > 0 ? item.callAvg.toFixed(2) : '-';
                    
                    priceDisplay = '<div class="price-cell">';
                    if (highlight) {
                        priceDisplay += `
                            <div class="price-item price-highlight">
                                <span class="price-icon">🔥</span>
                                <span class="price-value">${lastStr}</span>
                            </div>
                        `;
                    } else {
                        priceDisplay += `
                            <div class="price-item">
                                <span class="price-value">${lastStr}</span>
                            </div>
                        `;
                    }
                    priceDisplay += `
                        <span style="color: #cbd5e0;">/</span>
                        <div class="price-item">
                            <span class="price-value" style="color: #94a3b8;">${avgStr}</span>
                        </div>
                    </div>`;
                } else if (item.direction === 'P' && (item.putLast > 0 || item.putAvg > 0)) {
                    const highlight = item.putAvg > 0 && item.putLast > item.putAvg;
                    const lastStr = item.putLast > 0 ? item.putLast.toFixed(2) : '-';
                    const avgStr = item.putAvg > 0 ? item.putAvg.toFixed(2) : '-';
                    
                    priceDisplay = '<div class="price-cell">';
                    if (highlight) {
                        priceDisplay += `
                            <div class="price-item price-highlight">
                                <span class="price-icon">🔥</span>
                                <span class="price-value">${lastStr}</span>
                            </div>
                        `;
                    } else {
                        priceDisplay += `
                            <div class="price-item">
                                <span class="price-value">${lastStr}</span>
                            </div>
                        `;
                    }
                    priceDisplay += `
                        <span style="color: #cbd5e0;">/</span>
                        <div class="price-item">
                            <span class="price-value" style="color: #94a3b8;">${avgStr}</span>
                        </div>
                    </div>`;
                }
                
                // 添加ATM标记
                let strikeDisplay = `<strong>${item.strike.toFixed(2)}</strong>`;
                if (isATM) {
                    strikeDisplay += '<span class="atm-badge">ATM</span>';
                }
                
                html += `
                    <tr class="${isATM ? 'atm-row' : ''}">
                        <td>${strikeDisplay}</td>
                        <td style="color: #10b981;">${item.callOI.toLocaleString()}</td>
                        <td style="color: #ef4444;">${item.putOI.toLocaleString()}</td>
                        <td><strong>${item.netOI.toLocaleString()}</strong></td>
                        <td>
                            <span class="net-direction ${dirClass}">${dirText}</span>
                        </td>
                        <td>${priceDisplay}</td>
                        <td>
                            <div class="oi-bar-container">
                                <div class="oi-bar net" style="width: ${barWidth}%;"></div>
                            </div>
                        </td>
                    </tr>
                `;
            });
            
            html += `
                            </tbody>
                        </table>
                    </div>
                </div>
            `;
            
            return html;
        }
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("期权监控服务启动中...")
    print("请访问 http://localhost:5000")
    print("确保 OpenD 已经在运行")
    app.run(host='0.0.0.0', port=8000, debug=False)
