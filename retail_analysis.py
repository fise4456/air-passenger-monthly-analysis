import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os
import warnings
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# 忽略非关键警告
warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# ================= 配置区 =================
OUTPUT_DIR = 'output/retail_analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 中文字体设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="🛍️ 社会消费品零售总额分析", layout="wide", page_icon="📊")
st.title("🛍️ 社会消费品零售总额 深度分析平台")
st.markdown("*聚焦消费趋势 · 洞察经济活力*")

# ================= 1. 数据加载模块 =================
@st.cache_data(ttl=300)
def load_retail_data(filepath):
    """加载零售数据"""
    if not os.path.exists(filepath):
        return None
    
    file_ext = os.path.splitext(filepath)[1].lower()
    try:
        if file_ext == '.xlsx':
            df = pd.read_excel(filepath, engine='openpyxl')
        else:
            df = pd.read_csv(filepath, encoding='utf-8-sig' if os.path.getsize(filepath) < 100000 else 'gbk')
    except Exception as e:
        st.error(f"❌ 读取文件失败: {str(e)}")
        return None
    
    # 智能识别列名
    date_candidates = [c for c in df.columns if str(c).lower() in ['month', 'date', '时间', '月份', '年月']]
    value_candidates = [c for c in df.columns if str(c).lower() in ['moneyyy', 'retail', 'sales', '零售', '总额', '金额']]
    
    if not date_candidates or not value_candidates:
        st.warning("⚠️ 使用第1列为日期，第2列为数值")
        date_col, value_col = df.columns[0], df.columns[1]
    else:
        date_col, value_col = date_candidates[0], value_candidates[0]
    
    st.info(f"📄 识别: 日期列=`{date_col}`, 数值列=`{value_col}`, 共 `{len(df)}` 条记录")
    
    # 解析日期
    def parse_date(val):
        if pd.isna(val): return pd.NaT
        if isinstance(val, pd.Timestamp): return val
        try:
            val_str = str(int(float(val))) if str(val).replace('.','').isdigit() else str(val).strip()
            if len(val_str) == 6 and val_str.isdigit():
                return pd.Timestamp(year=int(val_str[:4]), month=int(val_str[4:]), day=1)
            return pd.to_datetime(val)
        except:
            return pd.NaT
    
    df[date_col] = df[date_col].apply(parse_date)
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col)
    
    ts = df.set_index(date_col)[value_col]
    ts.index.name = 'date'
    ts.name = 'retail_sales'
    
    return ts, df

# ================= 侧边栏配置 =================
st.sidebar.header("📁 数据配置")
retail_path = st.sidebar.text_input("🛍️ 零售数据路径", value="data/retail_sales_month_data.xlsx")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 分析参数")
rolling_window = st.sidebar.slider("🪟 滚动窗口 (月)", 3, 12, 6)
iqr_multiplier = st.sidebar.slider("🚨 异常值检测倍数", 1.0, 3.0, 1.5)
forecast_months = st.sidebar.slider("🔮 预测月数", 1, 12, 6)

# ================= 2. 加载数据 =================
st.subheader("📊 数据加载与概览")

result = load_retail_data(retail_path)
if result is None:
    st.error("❌ 请确保数据文件存在且格式正确")
    st.stop()

ts, raw_df = result

# 数据概览
col1, col2, col3, col4 = st.columns(4)
col1.metric("📅 总月份数", f"{len(ts)} 月")
col2.metric("⏰ 时间跨度", f"{ts.index.min().strftime('%Y-%m')} ~ {ts.index.max().strftime('%Y-%m')}")
col3.metric("💰 最新值", f"{ts.iloc[-1]:,.1f} 亿元")
col4.metric("📈 平均值", f"{ts.mean():,.1f} 亿元")

with st.expander("🔍 查看原始数据"):
    st.dataframe(ts.reset_index().tail(24), use_container_width=True)

# ================= 🎯 3. 中位数深度分析（核心） =================
st.subheader("📊 中位数深度分析 (核心)")

# 基础统计
median_val = ts.median()
mean_val = ts.mean()
mad = (ts - median_val).abs().median()
q1, q3 = ts.quantile(0.25), ts.quantile(0.75)
iqr = q3 - q1
cv = ts.std() / mean_val * 100

st.markdown("### 🔢 关键统计指标")

col_stat1, col_stat2, col_stat3, col_stat4, col_stat5 = st.columns(5)
col_stat1.metric("📊 中位数", f"{median_val:,.1f} 亿元", help="稳健的中心趋势指标")
col_stat2.metric("📈 均值", f"{mean_val:,.1f} 亿元", delta=f"{(mean_val/median_val-1)*100:+.1f}% vs 中位数")
col_stat3.metric("📏 MAD", f"{mad:,.1f} 亿元", help="中位数绝对偏差（稳健离散度）")
col_stat4.metric("📐 IQR", f"{iqr:,.1f} 亿元", help="四分位距（中间50%数据范围）")
col_stat5.metric("🔄 变异系数", f"{cv:.1f}%", help="标准差/均值：相对离散程度")

# 中位数 vs 均值解读
st.markdown("### 💡 数据分布特征")
col_interp1, col_interp2, col_interp3 = st.columns(3)

skewness = stats.skew(ts.dropna())
with col_interp1:
    if abs(mean_val - median_val) / median_val > 0.1:
        st.warning("⚠️ 均值与中位数差异>10%\n\n**建议优先参考中位数**\n\n数据存在偏态或极端值")
    else:
        st.success("✅ 均值与中位数接近\n\n数据分布较对称\n\n两者均可参考")

with col_interp2:
    if skewness > 0.5:
        st.info("📈 右偏分布 (偏度={:.2f})\n\n存在高值长尾\n\n少数月份消费特别旺盛".format(skewness))
    elif skewness < -0.5:
        st.info("📉 左偏分布 (偏度={:.2f})\n\n存在低值长尾\n\n少数月份消费特别低迷".format(skewness))
    else:
        st.success("✅ 分布基本对称 (偏度={:.2f})".format(skewness))

with col_interp3:
    if cv > 15:
        st.warning("📊 波动较大 (CV={:.1f}%)\n\n消费稳定性一般\n\n需关注波动原因".format(cv))
    else:
        st.success("📊 波动较小 (CV={:.1f}%)\n\n消费较为稳定".format(cv))

# 滚动中位数趋势
st.markdown("### 📈 滚动中位数趋势")

rolling_median = ts.rolling(window=rolling_window, min_periods=3).median()
rolling_mean = ts.rolling(window=rolling_window, min_periods=3).mean()

fig_roll, ax_roll = plt.subplots(figsize=(12, 5))

ax_roll.plot(ts.index, ts.values, 'o-', color='#1f77b4', alpha=0.5, markersize=4, label='月度实际值')
ax_roll.plot(rolling_median.index, rolling_median.values, '-', color='#d62728', linewidth=3, label=f'{rolling_window}月滚动中位数')
ax_roll.plot(rolling_mean.index, rolling_mean.values, '--', color='#2ca02c', linewidth=2, label=f'{rolling_window}月滚动均值')

ax_roll.axhline(median_val, color='gray', linestyle=':', linewidth=2, label=f'全局中位数 ({median_val:,.0f})')

if st.checkbox("🎨 显示中位数±MAD区间", value=True):
    ax_roll.fill_between(rolling_median.index, 
                        rolling_median - mad,
                        rolling_median + mad,
                        color='#d62728', alpha=0.1, label='中位数±MAD')

ax_roll.set_xlabel("时间", fontsize=12)
ax_roll.set_ylabel("零售总额 (亿元)", fontsize=11)
ax_roll.set_title("📊 社会消费品零售总额趋势 (滚动中位数)", fontsize=14, pad=12)
ax_roll.legend(loc='upper left', fontsize=9)
ax_roll.grid(True, linestyle='--', alpha=0.4)
ax_roll.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

st.pyplot(fig_roll)
fig_roll.savefig(os.path.join(OUTPUT_DIR, 'retail_trend_median.png'), dpi=300, bbox_inches='tight')
plt.close(fig_roll)
st.success(f"📁 趋势图已保存: `output/retail_analysis/retail_trend_median.png`")

# ================= 4. 同比增长率分析 =================
st.subheader("📈 同比增长率分析 (YoY)")

yoy_growth = ts.pct_change(periods=12) * 100

latest_yoy = yoy_growth.iloc[-1] if not pd.isna(yoy_growth.iloc[-1]) else None

col_yoy1, col_yoy2, col_yoy3 = st.columns(3)
col_yoy1.metric("📊 最新同比增长", f"{latest_yoy:+.2f}%" if latest_yoy else "N/A", 
                delta="正增长" if latest_yoy and latest_yoy > 0 else "负增长" if latest_yoy and latest_yoy < 0 else "N/A",
                delta_color="normal" if latest_yoy and latest_yoy > 0 else "inverse" if latest_yoy and latest_yoy < 0 else "off")
col_yoy2.metric("📈 平均同比增长", f"{yoy_growth.mean():+.2f}%" if len(yoy_growth.dropna()) > 0 else "N/A")
col_yoy3.metric("📉 同比波动性", f"±{yoy_growth.std():.2f}%" if len(yoy_growth.dropna()) > 0 else "N/A")

# 同比增长率趋势图
fig_yoy, ax_yoy = plt.subplots(figsize=(12, 5))

colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in yoy_growth.values]
ax_yoy.bar(yoy_growth.index, yoy_growth.values, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
ax_yoy.axhline(0, color='gray', linestyle='--', linewidth=1.5)
ax_yoy.axhline(yoy_growth.mean(), color='blue', linestyle=':', linewidth=2, label=f'平均同比 ({yoy_growth.mean():.2f}%)')

# ✅ 修复：使用手动计算的MAD替代 .mad() 方法
yoy_mad = (yoy_growth - yoy_growth.median()).abs().median()
yoy_outliers = yoy_growth[np.abs(yoy_growth - yoy_growth.median()) > 2*yoy_mad]

if len(yoy_outliers) > 0:
    ax_yoy.scatter(yoy_outliers.index, yoy_outliers.values, color='red', s=100, zorder=5, marker='x', label='异常波动')

ax_yoy.set_xlabel("时间", fontsize=11)
ax_yoy.set_ylabel("同比增长率 (%)", fontsize=11)
ax_yoy.set_title("📊 社会消费品零售总额同比增长率", fontsize=14, pad=12)
ax_yoy.legend(loc='upper left')
ax_yoy.grid(True, axis='y', linestyle='--', alpha=0.4)
ax_yoy.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

st.pyplot(fig_yoy)
fig_yoy.savefig(os.path.join(OUTPUT_DIR, 'retail_yoy_growth.png'), dpi=300, bbox_inches='tight')
plt.close(fig_yoy)

# ================= 5. 环比增长率分析 =================
st.subheader("📊 环比增长率分析 (MoM)")

mom_growth = ts.pct_change() * 100

col_mom1, col_mom2 = st.columns(2)
col_mom1.metric("📈 最新环比增长", f"{mom_growth.iloc[-1]:+.2f}%" if not pd.isna(mom_growth.iloc[-1]) else "N/A",
                delta="正增长" if not pd.isna(mom_growth.iloc[-1]) and mom_growth.iloc[-1] > 0 else "负增长",
                delta_color="normal" if not pd.isna(mom_growth.iloc[-1]) and mom_growth.iloc[-1] > 0 else "inverse")
col_mom2.metric("📊 平均环比增长", f"{mom_growth.mean():+.2f}%" if len(mom_growth.dropna()) > 0 else "N/A")

fig_mom, ax_mom = plt.subplots(figsize=(12, 4))

colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in mom_growth.values]
ax_mom.bar(mom_growth.index, mom_growth.values, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
ax_mom.axhline(0, color='gray', linestyle='--', linewidth=1.5)

ax_mom.set_xlabel("时间", fontsize=11)
ax_mom.set_ylabel("环比增长率 (%)", fontsize=11)
ax_mom.set_title("📊 社会消费品零售总额环比增长率", fontsize=14, pad=12)
ax_mom.grid(True, axis='y', linestyle='--', alpha=0.4)
ax_mom.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

st.pyplot(fig_mom)
fig_mom.savefig(os.path.join(OUTPUT_DIR, 'retail_mom_growth.png'), dpi=300, bbox_inches='tight')
plt.close(fig_mom)

# ================= 6. 季节性分解 =================
st.subheader("🔄 季节性分解分析")

if len(ts) >= 24:
    try:
        decomposition = seasonal_decompose(ts, model='additive', period=12, extrapolate_trend='freq')
        
        fig_decomp, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        
        decomposition.observed.plot(ax=axes[0], title='① 原始数据', color='#1f77b4', linewidth=1.5)
        decomposition.trend.plot(ax=axes[1], title='② 趋势成分 (Trend)', color='#2ca02c', linewidth=2)
        decomposition.seasonal.plot(ax=axes[2], title='③ 季节成分 (Seasonal)', color='#ff7f0e', linewidth=1.5)
        decomposition.resid.plot(ax=axes[3], title='④ 残差成分 (Residual)', color='#d62728', linewidth=1, alpha=0.7)
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.set_ylabel("亿元", fontsize=10)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        st.pyplot(fig_decomp)
        fig_decomp.savefig(os.path.join(OUTPUT_DIR, 'retail_seasonal_decomposition.png'), dpi=300, bbox_inches='tight')
        plt.close(fig_decomp)
        st.success(f"📁 分解图已保存: `output/retail_analysis/retail_seasonal_decomposition.png`")
        
        # 季节性规律分析
        st.markdown("### 📅 月度季节性规律")
        seasonal_pattern = decomposition.seasonal.groupby(ts.index.month).mean()
        
        peak_month = seasonal_pattern.idxmax()
        low_month = seasonal_pattern.idxmin()
        
        month_names = {1: '1月', 2: '2月', 3: '3月', 4: '4月', 5: '5月', 6: '6月',
                      7: '7月', 8: '8月', 9: '9月', 10: '10月', 11: '11月', 12: '12月'}
        
        col_season1, col_season2, col_season3 = st.columns(3)
        col_season1.success(f" 消费旺季: **{month_names.get(peak_month, str(peak_month)+'月')}**\n\n季节效应: +{seasonal_pattern.max():,.1f}亿元")
        col_season2.error(f"🔻 消费淡季: **{month_names.get(low_month, str(low_month)+'月')}**\n\n季节效应: {seasonal_pattern.min():,.1f}亿元")
        col_season3.info(f"📊 季节波动幅度: **{seasonal_pattern.max() - seasonal_pattern.min():,.1f}亿元**")
        
        fig_season, ax_season = plt.subplots(figsize=(10, 5))
        bars = ax_season.bar(range(1, 13), seasonal_pattern.values, color='#ff7f0e', alpha=0.7, edgecolor='black')
        ax_season.axhline(0, color='gray', linestyle='--', linewidth=1.5)
        ax_season.set_xticks(range(1, 13))
        ax_season.set_xticklabels([month_names[i] for i in range(1, 13)])
        ax_season.set_xlabel("月份", fontsize=11)
        ax_season.set_ylabel("季节效应 (亿元)", fontsize=11)
        ax_season.set_title("📅 社会消费品零售月度季节性模式", fontsize=14, pad=12)
        ax_season.grid(True, axis='y', linestyle='--', alpha=0.4)
        plt.tight_layout()
        
        st.pyplot(fig_season)
        fig_season.savefig(os.path.join(OUTPUT_DIR, 'retail_seasonal_pattern.png'), dpi=300, bbox_inches='tight')
        plt.close(fig_season)
        
    except Exception as e:
        st.warning(f"⚠️ 季节性分解失败: {str(e)}")
else:
    st.info(f"💡 季节性分解需要至少24个月数据，当前仅 {len(ts)} 个月")

# ================= 7. 异常值检测 =================
st.subheader("🚨 异常值检测 (基于中位数+IQR)")

def detect_outliers_iqr(series, multiplier=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    outliers = series[(series < lower) | (series > upper)]
    return outliers, lower, upper

outliers, lower_bound, upper_bound = detect_outliers_iqr(ts, iqr_multiplier)

col_out1, col_out2, col_out3 = st.columns(3)
col_out1.metric("📊 正常区间", f"[{lower_bound:,.0f}, {upper_bound:,.0f}] 亿元")
col_out2.metric("🚨 异常值数量", f"{len(outliers)} 个")
col_out3.metric("📈 异常值占比", f"{len(outliers)/len(ts)*100:.1f}%")

if len(outliers) > 0:
    st.warning(f"⚠️ 检测到 `{len(outliers)}` 个异常月份:")
    st.dataframe(outliers.reset_index().rename(columns={'retail_sales': '零售总额(亿元)'}), use_container_width=True)
    
    fig_out, ax_out = plt.subplots(figsize=(12, 5))
    ax_out.plot(ts.index, ts.values, 'o-', color='#1f77b4', alpha=0.6, markersize=4, label='正常值')
    ax_out.scatter(outliers.index, outliers.values, color='red', s=120, zorder=5, marker='x', label='异常值', linewidth=2)
    ax_out.axhline(lower_bound, color='orange', linestyle='--', linewidth=1.5, label=f'下界 ({lower_bound:,.0f})')
    ax_out.axhline(upper_bound, color='orange', linestyle='--', linewidth=1.5, label=f'上界 ({upper_bound:,.0f})')
    ax_out.set_xlabel("时间", fontsize=11)
    ax_out.set_ylabel("零售总额 (亿元)", fontsize=11)
    ax_out.set_title("🚨 异常值检测 (中位数+IQR方法)", fontsize=14, pad=12)
    ax_out.legend(loc='upper left')
    ax_out.grid(True, linestyle='--', alpha=0.4)
    ax_out.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    st.pyplot(fig_out)
    fig_out.savefig(os.path.join(OUTPUT_DIR, 'retail_outlier_detection.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_out)
else:
    st.success("✅ 未检测到显著异常值，数据较为平稳")

# ================= 8. 预测分析 =================
st.subheader("🔮 短期预测分析")

if len(ts) >= 24:
    st.markdown("### Holt-Winters 季节性指数平滑预测")
    
    try:
        model = ExponentialSmoothing(ts, trend='add', seasonal='add', seasonal_periods=12)
        fitted_model = model.fit()
        forecast = fitted_model.forecast(forecast_months)
        
        resid_std = fitted_model.resid.std()
        forecast_upper = forecast + 1.96 * resid_std
        forecast_lower = forecast - 1.96 * resid_std
        
        st.markdown(f"**📅 未来 {forecast_months} 个月预测:**")
        
        forecast_df = pd.DataFrame({
            '预测月份': forecast.index.strftime('%Y-%m'),
            '预测值 (亿元)': forecast.values.round(1),
            '95%置信下限': forecast_lower.values.round(1),
            '95%置信上限': forecast_upper.values.round(1)
        })
        st.dataframe(forecast_df, use_container_width=True)
        
        fig_fore, ax_fore = plt.subplots(figsize=(12, 5))
        
        hist_plot = ts.tail(24)
        ax_fore.plot(hist_plot.index, hist_plot.values, 'o-', color='#1f77b4', linewidth=2, label='历史数据', markersize=4)
        ax_fore.plot(forecast.index, forecast.values, 's--', color='#d62728', linewidth=2, label='预测值', markersize=5)
        ax_fore.fill_between(forecast.index, forecast_lower, forecast_upper, color='#d62728', alpha=0.2, label='95%置信区间')
        
        ax_fore.set_xlabel("时间", fontsize=11)
        ax_fore.set_ylabel("零售总额 (亿元)", fontsize=11)
        ax_fore.set_title(f"🔮 社会消费品零售总额预测 (未来{forecast_months}个月)", fontsize=14, pad=12)
        ax_fore.legend(loc='upper left')
        ax_fore.grid(True, linestyle='--', alpha=0.4)
        ax_fore.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        st.pyplot(fig_fore)
        fig_fore.savefig(os.path.join(OUTPUT_DIR, 'retail_forecast.png'), dpi=300, bbox_inches='tight')
        plt.close(fig_fore)
        st.success(f"📁 预测图已保存: `output/retail_analysis/retail_forecast.png`")
        
        forecast_growth = (forecast.iloc[-1] - ts.iloc[-1]) / ts.iloc[-1] * 100
        if forecast_growth > 5:
            st.success(f"📈 预测趋势: **强劲增长** (末期较最新值增长 {forecast_growth:+.2f}%)")
        elif forecast_growth > 0:
            st.info(f"📈 预测趋势: **温和增长** (末期较最新值增长 {forecast_growth:+.2f}%)")
        elif forecast_growth > -5:
            st.warning(f"📉 预测趋势: **小幅下滑** (末期较最新值变化 {forecast_growth:+.2f}%)")
        else:
            st.error(f"📉 预测趋势: **明显下滑** (末期较最新值变化 {forecast_growth:+.2f}%)")
        
    except Exception as e:
        st.warning(f"⚠️ 预测模型拟合失败: {str(e)}")
else:
    st.info(f"💡 预测需要至少24个月数据，当前仅 {len(ts)} 个月")

# ================= 9. 导出功能 =================
st.subheader("💾 导出分析结果")

col_exp1, col_exp2, col_exp3 = st.columns(3)

with col_exp1:
    if st.button("📥 导出统计汇总"):
        summary = pd.DataFrame({
            '指标': ['中位数', '均值', 'MAD', 'IQR', '变异系数', '最新值', '同比增长', '环比增长'],
            '值': [f"{median_val:,.1f}", f"{mean_val:,.1f}", f"{mad:,.1f}", f"{iqr:,.1f}", 
                   f"{cv:.1f}%", f"{ts.iloc[-1]:,.1f}", 
                   f"{latest_yoy:+.2f}%" if latest_yoy else "N/A",
                   f"{mom_growth.iloc[-1]:+.2f}%" if not pd.isna(mom_growth.iloc[-1]) else "N/A"]
        })
        summary.to_excel(os.path.join(OUTPUT_DIR, 'retail_summary.xlsx'), index=False)
        st.success(f"✅ 已导出: `output/retail_analysis/retail_summary.xlsx`")

with col_exp2:
    if st.button("📊 导出所有图表"):
        import zipfile
        zip_path = os.path.join(OUTPUT_DIR, 'retail_analysis_report.zip')
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for f in os.listdir(OUTPUT_DIR):
                if f.endswith('.png'):
                    zipf.write(os.path.join(OUTPUT_DIR, f), arcname=f)
        st.success(f"✅ 已打包: `output/retail_analysis/retail_analysis_report.zip`")
        with open(zip_path, 'rb') as f:
            st.download_button("⬇️ 点击下载ZIP", f, file_name='retail_analysis_report.zip', mime='application/zip')

with col_exp3:
    if st.button("📋 导出原始数据"):
        ts.reset_index().to_excel(os.path.join(OUTPUT_DIR, 'retail_raw_data.xlsx'), index=False)
        st.success(f"✅ 已导出: `output/retail_analysis/retail_raw_data.xlsx`")

# ================= 页脚 =================
st.markdown("---")
st.markdown("*🎯 分析维度: 中位数统计 · 增长分析 · 季节性分解 · 异常检测 · 趋势预测*")
st.markdown(f"*📁 所有输出已保存至: `{os.path.abspath(OUTPUT_DIR)}`*")