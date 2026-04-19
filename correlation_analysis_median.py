import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os
import warnings
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.seasonal import seasonal_decompose

# 忽略非关键警告
warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# ================= 配置区 =================
OUTPUT_DIR = 'output/correlation'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 中文字体设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="🛍️✈️ 中位数相关性分析", layout="wide", page_icon="📊")
st.title("🛍️️ 社会商品零售 × 航空旅客 中位数深度分析平台")
st.markdown("*以中位数为核心 · 探索稳健关联规律*")

# ================= 1. 数据加载模块 =================
@st.cache_data(ttl=300)
def load_single_data(filepath, date_col_name, value_col_name, series_name):
    """加载单个时间序列数据"""
    if not os.path.exists(filepath):
        return None
    
    file_ext = os.path.splitext(filepath)[1].lower()
    try:
        if file_ext == '.xlsx':
            df = pd.read_excel(filepath, engine='openpyxl')
        else:
            df = pd.read_csv(filepath, encoding='utf-8-sig' if os.path.getsize(filepath) < 100000 else 'gbk')
    except Exception as e:
        st.error(f"❌ 读取 {series_name} 失败: {str(e)}")
        return None
    
    # 智能识别列名
    date_candidates = [c for c in df.columns if str(c).lower() in [date_col_name.lower(), 'month', 'date', '时间', '月份', '年月']]
    value_candidates = [c for c in df.columns if str(c).lower() in [value_col_name.lower(), 'value', 'amount', '数量', '总额', '旅客', 'money']]
    
    if not date_candidates or not value_candidates:
        st.warning(f"⚠️ {series_name}: 使用第1列为日期，第2列为数值")
        date_col, value_col = df.columns[0], df.columns[1]
    else:
        date_col, value_col = date_candidates[0], value_candidates[0]
    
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
    ts.name = series_name
    return ts, df[[date_col, value_col]]

# ================= 侧边栏：文件配置 =================
st.sidebar.header("📁 数据文件配置")

aviation_path = st.sidebar.text_input("✈️ 航空旅客数据路径", value="data/air_passengers_month_data.xlsx")
aviation_date_col = st.sidebar.text_input("航空数据-日期列名", value="Month")
aviation_value_col = st.sidebar.text_input("航空数据-数值列名", value="Passengers")

retail_path = st.sidebar.text_input("🛍️ 社会商品零售数据路径", value="data/retail_sales_month_data.xlsx")
retail_date_col = st.sidebar.text_input("零售数据-日期列名", value="Month")
retail_value_col = st.sidebar.text_input("零售数据-数值列名", value="MoneyYY")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 分析参数")
corr_method = st.sidebar.radio("📐 相关系数方法", ["Pearson (线性)", "Spearman (秩相关)", "Kendall (一致性)"], index=1)
max_lag = st.sidebar.slider("🔄 最大滞后月数", 0, 12, 6)
normalize_data = st.sidebar.checkbox("📏 数据标准化 (Z-Score)", value=True)

# 🎯 中位数分析专属参数
st.sidebar.markdown("---")
st.sidebar.header("📊 中位数分析配置")
rolling_window = st.sidebar.slider("🪟 滚动中位数窗口 (月)", 3, 12, 6, help="计算滚动中位数的时间窗口")
iqr_multiplier = st.sidebar.slider("🚨 异常值检测倍数 (IQR)", 1.0, 3.0, 1.5, help="IQR倍数：1.5=温和，3.0=严格")
show_median_band = st.sidebar.checkbox("🎨 显示中位数±MAD区间", value=True)

# ================= 2. 加载并对齐数据 =================
st.subheader("📊 数据加载与对齐")

aviation_result = load_single_data(aviation_path, aviation_date_col, aviation_value_col, "aviation")
retail_result = load_single_data(retail_path, retail_date_col, retail_value_col, "retail")

if aviation_result is None or retail_result is None:
    st.error("❌ 请确保两个数据文件都存在且格式正确")
    st.stop()

aviation_ts, aviation_df = aviation_result
retail_ts, retail_df = retail_result

# 按日期对齐
merged_df = pd.DataFrame({'aviation': aviation_ts, 'retail': retail_ts}).dropna()
merged_df = merged_df.sort_index()

col1, col2, col3 = st.columns(3)
col1.metric("✈️ 航空数据", f"{len(aviation_ts)} 月", f"{aviation_ts.index.min().strftime('%Y-%m')}~{aviation_ts.index.max().strftime('%Y-%m')}")
col2.metric("🛍️ 零售数据", f"{len(retail_ts)} 月", f"{retail_ts.index.min().strftime('%Y-%m')}~{retail_ts.index.max().strftime('%Y-%m')}")
col3.metric("✅ 对齐后", f"{len(merged_df)} 月")

if len(merged_df) < 12:
    st.warning(f"⚠️ 对齐后数据仅 {len(merged_df)} 个月，建议至少12个月")

with st.expander("🔍 查看对齐后的数据"):
    st.dataframe(merged_df.round(2).tail(24), use_container_width=True)

# ================= 🎯 3. 中位数深度分析（核心模块） =================
st.subheader("📊 中位数深度分析 (核心)")

# --- 3.1 基础中位数统计 ---
st.markdown("### 🔢 基础统计：均值 vs 中位数")

def calc_median_stats(series):
    median = series.median()
    mean = series.mean()
    mad = (series - median).abs().median()
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    skew = stats.skew(series.dropna())
    return {'median': median, 'mean': mean, 'mad': mad, 'q1': q1, 'q3': q3, 'iqr': iqr, 'skew': skew}

aviation_stats = calc_median_stats(merged_df['aviation'])
retail_stats = calc_median_stats(merged_df['retail'])

col_s1, col_s2 = st.columns(2)

with col_s1:
    st.markdown("**✈️ 航空旅客统计**")
    st.metric("📊 中位数", f"{aviation_stats['median']:,.0f}")
    st.metric("📈 均值", f"{aviation_stats['mean']:,.0f}", 
              delta=f"{(aviation_stats['mean']/aviation_stats['median']-1)*100:+.1f}% vs 中位数")
    st.metric("📏 MAD", f"{aviation_stats['mad']:,.0f}", help="中位数绝对偏差：稳健离散度指标")
    st.metric("🔄 偏度", f"{aviation_stats['skew']:.2f}", 
              help=">0: 右偏(长尾在高值) | <0: 左偏 | ≈0: 对称")

with col_s2:
    st.markdown("**🛍️ 商品零售统计**")
    st.metric("📊 中位数", f"{retail_stats['median']:,.0f}")
    st.metric("📈 均值", f"{retail_stats['mean']:,.0f}", 
              delta=f"{(retail_stats['mean']/retail_stats['median']-1)*100:+.1f}% vs 中位数")
    st.metric("📏 MAD", f"{retail_stats['mad']:,.0f}", help="中位数绝对偏差")
    st.metric("🔄 偏度", f"{retail_stats['skew']:.2f}")

# 中位数 vs 均值解读
st.markdown("**💡 中位数解读建议**:")
col_interp1, col_interp2 = st.columns(2)
with col_interp1:
    if abs(aviation_stats['mean'] - aviation_stats['median']) / aviation_stats['median'] > 0.1:
        st.warning("✈️ 航空数据：均值与中位数差异>10%，**建议优先参考中位数**（可能存在极端值）")
    else:
        st.success("✈️ 航空数据：均值与中位数接近，分布较对称")
with col_interp2:
    if abs(retail_stats['mean'] - retail_stats['median']) / retail_stats['median'] > 0.1:
        st.warning("🛍️ 零售数据：均值与中位数差异>10%，**建议优先参考中位数**")
    else:
        st.success("🛍️ 零售数据：均值与中位数接近，分布较对称")

# --- 3.2 滚动中位数趋势对比 ---
st.markdown("### 📈 滚动中位数趋势对比")

aviation_rolling_median = merged_df['aviation'].rolling(window=rolling_window, min_periods=3).median()
retail_rolling_median = merged_df['retail'].rolling(window=rolling_window, min_periods=3).median()

plot_df = merged_df.copy()
if normalize_data:
    plot_df = (plot_df - plot_df.mean()) / plot_df.std()
    aviation_rolling_median = (aviation_rolling_median - merged_df['aviation'].mean()) / merged_df['aviation'].std()
    retail_rolling_median = (retail_rolling_median - merged_df['retail'].mean()) / merged_df['retail'].std()

fig_roll_med, ax_roll_med = plt.subplots(figsize=(12, 6))

if normalize_data:
    ax_roll_med.plot(plot_df.index, plot_df['aviation'], 'o-', color='#1f77b4', alpha=0.3, markersize=3, label='✈️ 航空 (原始)')
    ax_roll_med.plot(plot_df.index, plot_df['retail'], 's--', color='#2ca02c', alpha=0.3, markersize=3, label='🛍️ 零售 (原始)')
    
ax_roll_med.plot(aviation_rolling_median.index, aviation_rolling_median.values, 
                '-', color='#1f77b4', linewidth=3, label=f'✈️ 航空 {rolling_window}月滚动中位数')
ax_roll_med.plot(retail_rolling_median.index, retail_rolling_median.values, 
                '-', color='#2ca02c', linewidth=3, label=f'🛍️ 零售 {rolling_window}月滚动中位数')

if show_median_band and not normalize_data:
    ax_roll_med.fill_between(aviation_rolling_median.index, 
                            aviation_rolling_median - aviation_stats['mad']/aviation_stats['median']*aviation_rolling_median,
                            aviation_rolling_median + aviation_stats['mad']/aviation_stats['median']*aviation_rolling_median,
                            color='#1f77b4', alpha=0.1, label='✈️ 中位数±相对MAD')
    ax_roll_med.fill_between(retail_rolling_median.index,
                            retail_rolling_median - retail_stats['mad']/retail_stats['median']*retail_rolling_median,
                            retail_rolling_median + retail_stats['mad']/retail_stats['median']*retail_rolling_median,
                            color='#2ca02c', alpha=0.1, label='🛍️ 中位数±相对MAD')

ax_roll_med.set_xlabel("时间", fontsize=12)
ax_roll_med.set_ylabel("数值 (" + ("标准化" if normalize_data else "原始") + ")", fontsize=11)
ax_roll_med.set_title(f"📊 滚动中位数趋势对比 ({rolling_window}月窗口)", fontsize=14, pad=12)
ax_roll_med.legend(loc='upper left', fontsize=9)
ax_roll_med.grid(True, linestyle='--', alpha=0.4)
ax_roll_med.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

st.pyplot(fig_roll_med)
fig_roll_med.savefig(os.path.join(OUTPUT_DIR, 'rolling_median_trend.png'), dpi=300, bbox_inches='tight')
plt.close(fig_roll_med)
st.success(f"📁 滚动中位数图已保存: `output/correlation/rolling_median_trend.png`")

# --- 3.3 中位数比率分析 ---
st.markdown("### 🔗 中位数比率分析：航空/零售")

if not normalize_data:
    median_ratio = merged_df['aviation'] / merged_df['retail'] * 1000
    median_ratio_median = median_ratio.median()
    median_ratio_mad = (median_ratio - median_ratio_median).abs().median()
    
    col_ratio1, col_ratio2, col_ratio3 = st.columns(3)
    col_ratio1.metric("📊 比率中位数", f"{median_ratio_median:.2f}", help="每万元零售总额对应的航空旅客数(×1000)")
    col_ratio2.metric("📏 比率MAD", f"{median_ratio_mad:.2f}", help="比率的中位数绝对偏差")
    col_ratio3.metric("🔄 比率变异系数", f"{median_ratio_mad/median_ratio_median*100:.1f}%" if median_ratio_median != 0 else "N/A", help="MAD/中位数：比率稳定性指标")
    
    fig_ratio, ax_ratio = plt.subplots(figsize=(10, 5))
    rolling_ratio_median = median_ratio.rolling(window=rolling_window, min_periods=3).median()
    
    ax_ratio.plot(median_ratio.index, median_ratio.values, 'o', color='#7f7f7f', alpha=0.4, markersize=3, label='月度比率')
    ax_ratio.plot(rolling_ratio_median.index, rolling_ratio_median.values, '-', color='#9467bd', linewidth=2.5, label=f'{rolling_window}月滚动中位数')
    ax_ratio.axhline(median_ratio_median, color='red', linestyle='--', linewidth=2, label=f'全局中位数 ({median_ratio_median:.2f})')
    
    if show_median_band:
        ax_ratio.fill_between(rolling_ratio_median.index,
                             rolling_ratio_median - median_ratio_mad,
                             rolling_ratio_median + median_ratio_mad,
                             color='#9467bd', alpha=0.2, label='中位数±MAD')
    
    ax_ratio.set_xlabel("时间", fontsize=11)
    ax_ratio.set_ylabel("航空旅客/零售总额 (×1000)", fontsize=11)
    ax_ratio.set_title("🔗 航空-零售中位数比率趋势", fontsize=13, pad=12)
    ax_ratio.legend(loc='best')
    ax_ratio.grid(True, linestyle='--', alpha=0.4)
    ax_ratio.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    st.pyplot(fig_ratio)
    fig_ratio.savefig(os.path.join(OUTPUT_DIR, 'median_ratio_trend.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_ratio)
    st.info(f"📁 比率趋势图已保存: `output/correlation/median_ratio_trend.png`")
    
    latest_ratio = median_ratio.iloc[-1] if len(median_ratio) > 0 else None
    if latest_ratio:
        if latest_ratio > median_ratio_median * 1.2:
            st.warning(f"⚠️ 最新比率 ({latest_ratio:.2f}) 高于中位数20%+，航空相对零售表现强劲")
        elif latest_ratio < median_ratio_median * 0.8:
            st.warning(f"⚠️ 最新比率 ({latest_ratio:.2f}) 低于中位数20%-，航空相对零售表现疲软")
        else:
            st.success(f"✅ 最新比率 ({latest_ratio:.2f}) 在中位数±20%合理区间")

# --- 3.4 基于中位数的异常检测 ---
st.markdown(f"### 🚨 基于中位数+IQR的异常值检测 (倍数={iqr_multiplier})")

def detect_median_outliers(series, multiplier=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    outliers = series[(series < lower_bound) | (series > upper_bound)]
    return outliers, lower_bound, upper_bound

aviation_outliers, av_low, av_high = detect_median_outliers(merged_df['aviation'], iqr_multiplier)
retail_outliers, rt_low, rt_high = detect_median_outliers(merged_df['retail'], iqr_multiplier)

col_out1, col_out2 = st.columns(2)
with col_out1:
    st.markdown("**✈️ 航空旅客异常值**")
    if len(aviation_outliers) > 0:
        st.warning(f"检测到 `{len(aviation_outliers)}` 个异常月份:")
        st.dataframe(aviation_outliers.reset_index().rename(columns={'aviation': '旅客量'}), use_container_width=True)
    else:
        st.success("✅ 无异常值")
    st.markdown(f"*正常区间: [{av_low:,.0f}, {av_high:,.0f}]*")

with col_out2:
    st.markdown("**🛍️ 商品零售异常值**")
    if len(retail_outliers) > 0:
        st.warning(f"检测到 `{len(retail_outliers)}` 个异常月份:")
        st.dataframe(retail_outliers.reset_index().rename(columns={'retail': '零售额'}), use_container_width=True)
    else:
        st.success("✅ 无异常值")
    st.markdown(f"*正常区间: [{rt_low:,.0f}, {rt_high:,.0f}]*")

# ================= 🎯 4. 季节性分解后相关性（新增A功能） =================
st.subheader("🔄 季节性分解后相关性（剔除季节干扰）")
st.markdown("*使用STL分解提取趋势成分，计算'去季节化'后的稳健相关性*")

method_map = {"Pearson (线性)": "pearson", "Spearman (秩相关)": "spearman", "Kendall (一致性)": "kendall"}
corr_method_key = method_map[corr_method]

if len(merged_df) >= 24:
    try:
        aviation_decomp = seasonal_decompose(
            merged_df['aviation'].dropna(), 
            model='additive', 
            period=12, 
            extrapolate_trend='freq'
        )
        retail_decomp = seasonal_decompose(
            merged_df['retail'].dropna(), 
            model='additive', 
            period=12, 
            extrapolate_trend='freq'
        )
        
        aviation_trend = aviation_decomp.trend.dropna()
        retail_trend = retail_decomp.trend.dropna()
        
        trend_df = pd.DataFrame({
            'aviation_trend': aviation_trend,
            'retail_trend': retail_trend
        }).dropna()
        
        if len(trend_df) >= 12:
            av_trend_median = trend_df['aviation_trend'].median()
            rt_trend_median = trend_df['retail_trend'].median()
            
            av_centered = trend_df['aviation_trend'] - av_trend_median
            rt_centered = trend_df['retail_trend'] - rt_trend_median
            
            if corr_method_key == 'pearson':
                trend_corr, trend_p = stats.pearsonr(av_centered, rt_centered)
            elif corr_method_key == 'spearman':
                trend_corr, trend_p = stats.spearmanr(av_centered, rt_centered)
            else:
                trend_corr, trend_p = stats.kendalltau(av_centered, rt_centered)
            
            # 计算原始相关系数用于对比
            av_med = merged_df['aviation'].median()
            rt_med = merged_df['retail'].median()
            av_c = merged_df['aviation'] - av_med
            rt_c = merged_df['retail'] - rt_med
            
            if corr_method_key == 'pearson':
                raw_corr, raw_p = stats.pearsonr(av_c, rt_c)
            elif corr_method_key == 'spearman':
                raw_corr, raw_p = stats.spearmanr(av_c, rt_c)
            else:
                raw_corr, raw_p = stats.kendalltau(av_c, rt_c)
            
            col_trend1, col_trend2, col_trend3 = st.columns(3)
            col_trend1.metric("📊 原始数据相关系数", f"{raw_corr:.4f}", 
                             delta=f"p={raw_p:.3f}", delta_color="normal")
            col_trend2.metric("🎯 趋势成分相关系数", f"{trend_corr:.4f}", 
                             delta=f"p={trend_p:.3f}", delta_color="normal")
            
            corr_diff = abs(trend_corr) - abs(raw_corr)
            col_trend3.metric("🔄 相关性变化", f"{corr_diff:+.4f}",
                             help="正值=剔除季节后相关性增强，负值=减弱")
            
            if trend_p < 0.05 and raw_p >= 0.05:
                st.success(f"✅ **关键发现**：剔除季节因素后，相关性变得显著 (p={trend_p:.3f}<0.05)！")
                st.info("💡 说明两指标的长期趋势存在关联，但短期季节波动掩盖了真实关系")
            elif abs(trend_corr) > abs(raw_corr) and abs(corr_diff) > 0.1:
                st.info(f"💡 趋势相关性 ({abs(trend_corr):.2f}) 强于原始相关 ({abs(raw_corr):.2f})，建议优先参考趋势分析结果")
            else:
                st.warning("⚠️ 剔除季节因素后相关性仍不显著，可能两指标受不同长期因素驱动")
            
            fig_trend, ax_trend = plt.subplots(figsize=(12, 5))
            
            av_norm = (trend_df['aviation_trend'] - trend_df['aviation_trend'].mean()) / trend_df['aviation_trend'].std()
            rt_norm = (trend_df['retail_trend'] - trend_df['retail_trend'].mean()) / trend_df['retail_trend'].std()
            
            ax_trend.plot(trend_df.index, av_norm, 'o-', color='#1f77b4', linewidth=2, label='✈️ 航空趋势 (标准化)', markersize=4)
            ax_trend.plot(trend_df.index, rt_norm, 's--', color='#2ca02c', linewidth=2, label='🛍️ 零售趋势 (标准化)', markersize=4)
            
            ax_trend.axhline(0, color='gray', linestyle=':', alpha=0.5, label='标准化中位数')
            
            ax_trend.set_xlabel("时间", fontsize=11)
            ax_trend.set_ylabel("标准化趋势值", fontsize=11)
            ax_trend.set_title("📈 季节性分解后：趋势成分对比", fontsize=14, pad=12)
            ax_trend.legend(loc='upper left')
            ax_trend.grid(True, linestyle='--', alpha=0.4)
            ax_trend.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            st.pyplot(fig_trend)
            fig_trend.savefig(os.path.join(OUTPUT_DIR, 'trend_component_correlation.png'), dpi=300, bbox_inches='tight')
            plt.close(fig_trend)
            st.info(f"📁 趋势对比图已保存: `output/correlation/trend_component_correlation.png`")
            
            st.session_state['trend_df'] = trend_df.copy()
            
        else:
            st.warning(f"💡 趋势成分数据不足 ({len(trend_df)}个月)，建议至少12个月")
            
    except Exception as e:
        st.warning(f"⚠️ 季节性分解失败: {str(e)}\n💡 可能原因：数据量不足或存在缺失值")
else:
    st.info(f"💡 季节性分解需要至少24个月数据，当前仅 {len(merged_df)} 个月")


# ================= 🎯 5. 滞后效应自动报告（新增B功能，已修复） =================
st.subheader("🔄 滞后效应自动报告")
st.markdown("*智能识别最佳领先/滞后关系，生成业务解读报告*")

lag_scan_range = range(-max_lag, max_lag+1)
lag_results = []

for lag in lag_scan_range:
    if lag < 0:
        df_lag = pd.DataFrame({
            'aviation': merged_df['aviation'],
            'retail_lagged': merged_df['retail'].shift(-lag)
        }).dropna()
        lag_label = f"零售领先 {-lag}月"
    elif lag > 0:
        df_lag = pd.DataFrame({
            'aviation': merged_df['aviation'],
            'retail_lagged': merged_df['retail'].shift(lag)
        }).dropna()
        lag_label = f"零售滞后 {lag}月"
    else:
        # ✅ 修复：同步时也使用相同列名
        df_lag = pd.DataFrame({
            'aviation': merged_df['aviation'],
            'retail_lagged': merged_df['retail']
        }).dropna()
        lag_label = "同步"
    
    if len(df_lag) >= 12:
        av_med = df_lag['aviation'].median()
        rt_med = df_lag['retail_lagged'].median()
        av_c = df_lag['aviation'] - av_med
        rt_c = df_lag['retail_lagged'] - rt_med
        
        if corr_method_key == 'pearson':
            corr_lag, p_lag = stats.pearsonr(av_c, rt_c)
        elif corr_method_key == 'spearman':
            corr_lag, p_lag = stats.spearmanr(av_c, rt_c)
        else:
            corr_lag, p_lag = stats.kendalltau(av_c, rt_c)
        
        lag_results.append({
            'lag_month': lag,
            'lag_label': lag_label,
            'corr': corr_lag,
            'p_value': p_lag,
            'n': len(df_lag),
            'significant': p_lag < 0.05
        })

lag_df = pd.DataFrame(lag_results)

if len(lag_df) > 0:
    significant_lags = lag_df[lag_df['significant']]
    
    if len(significant_lags) > 0:
        best_row = significant_lags.loc[significant_lags['corr'].abs().idxmax()]
        report_type = "✅ 统计显著"
    else:
        best_row = lag_df.loc[lag_df['corr'].abs().idxmax()]
        report_type = "⚠️ 未达显著"
    
    best_lag = int(best_row['lag_month'])
    best_corr = best_row['corr']
    best_p = best_row['p_value']
    
    st.markdown(f"### 📊 滞后效应分析结论 ({report_type})")
    
    col_rep1, col_rep2 = st.columns([2, 1])
    
    with col_rep1:
        if best_lag < 0:
            direction = f"🛍️ 零售总额 **领先** ✈️ 航空旅客 **{-best_lag} 个月**"
            business_impact = f"消费活跃度可作为航空需求的**先行指标**，建议提前{-best_lag}个月监测零售数据预判出行需求"
        elif best_lag > 0:
            direction = f"🛍️ 零售总额 **滞后** ✈️ 航空旅客 **{best_lag} 个月**"
            business_impact = f"航空出行可能**带动**后续消费（如旅游消费），建议关注出行高峰后{best_lag}个月的零售表现"
        else:
            direction = "✅ 两指标**同步变动**"
            business_impact = "零售与航空受共同因素驱动（如节假日、经济周期），建议联合监测"
        
        st.markdown(f"**🎯 最佳关系**：{direction}")
        st.markdown(f"**📈 相关系数**：{corr_method} r = {best_corr:.4f} (p = {best_p:.4f})")
        st.markdown(f"**💡 业务启示**：{business_impact}")
        
        confidence = "🔴 高" if best_p < 0.01 else "🟠 中" if best_p < 0.05 else "🟡 低"
        st.markdown(f"**🔍 结论置信度**：{confidence} (p={best_p:.4f})")
    
    with col_rep2:
        st.metric("📊 最佳相关系数", f"{best_corr:.4f}")
        st.metric("🔍 P值", f"{best_p:.4f}", delta="显著" if best_p<0.05 else "不显著", delta_color="normal" if best_p<0.05 else "inverse")
        st.metric("📅 有效样本", f"n={best_row['n']}")
    
    fig_lag_auto, ax_lag_auto = plt.subplots(figsize=(10, 5))
    
    colors = ['#2ecc71' if p<0.05 else '#95a5a6' for p in lag_df['p_value']]
    bars = ax_lag_auto.bar(lag_df['lag_month'], lag_df['corr'], color=colors, alpha=0.8, edgecolor='black')
    
    for i, (lag, corr, p) in enumerate(zip(lag_df['lag_month'], lag_df['corr'], lag_df['p_value'])):
        if p < 0.05:
            ax_lag_auto.text(lag, corr + np.sign(corr)*0.03, '*', ha='center', fontsize=14, color='red', fontweight='bold')
    
    ax_lag_auto.axvline(best_lag, color='red', linestyle='--', linewidth=2, label=f'最佳: {best_row["lag_label"]}')
    ax_lag_auto.axhline(0, color='gray', linestyle=':', alpha=0.5)
    
    ax_lag_auto.axhline(0.3, color='orange', linestyle=':', alpha=0.3, label='|r|>0.3 中等相关')
    ax_lag_auto.axhline(-0.3, color='orange', linestyle=':', alpha=0.3)
    ax_lag_auto.axhline(0.6, color='red', linestyle=':', alpha=0.3, label='|r|>0.6 强相关')
    ax_lag_auto.axhline(-0.6, color='red', linestyle=':', alpha=0.3)
    
    ax_lag_auto.set_xlabel("🔄 滞后月数 (负=零售领先, 正=零售滞后)", fontsize=11)
    ax_lag_auto.set_ylabel(f"{corr_method}相关系数", fontsize=11)
    ax_lag_auto.set_title("📊 滞后相关性扫描报告", fontsize=14, pad=12)
    ax_lag_auto.legend(loc='lower right', fontsize=9)
    ax_lag_auto.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    st.pyplot(fig_lag_auto)
    fig_lag_auto.savefig(os.path.join(OUTPUT_DIR, 'lag_effect_auto_report.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_lag_auto)
    st.success(f"📁 滞后报告图已保存: `output/correlation/lag_effect_auto_report.png`")
    
    with st.expander("📋 查看各滞后月数的详细统计"):
        display_df = lag_df.copy()
        display_df['相关性强度'] = display_df['corr'].abs().apply(
            lambda x: '🔴强' if x>=0.6 else '🟠中' if x>=0.4 else '🟡弱' if x>=0.2 else '⚪极弱'
        )
        display_df['显著性'] = display_df['p_value'].apply(
            lambda x: '✅显著' if x<0.05 else '❌不显著'
        )
        st.dataframe(
            display_df[['lag_label', 'corr', 'p_value', 'n', '相关性强度', '显著性']]
            .style.format({'corr': '{:.4f}', 'p_value': '{:.4f}'})
            .background_gradient(subset=['corr'], cmap='RdYlGn'),
            use_container_width=True
        )
    
    if st.button("📥 导出滞后效应报告"):
        export_lag = lag_df.copy()
        export_lag['业务解读'] = export_lag['lag_label'] + ': ' + export_lag['corr'].apply(
            lambda x: '强正相关' if x>=0.6 else '中正相关' if x>=0.3 else '弱相关' if x>=0.1 else '无相关'
            if x>=0 else '强负相关' if x<=-0.6 else '中负相关' if x<=-0.3 else '弱负相关'
        )
        export_lag.to_excel(os.path.join(OUTPUT_DIR, 'lag_effect_report.xlsx'), index=False)
        st.success(f"✅ 已导出: `output/correlation/lag_effect_report.xlsx`")

else:
    st.warning("💡 数据量不足，无法进行滞后效应分析")

# ================= 6. 导出功能 =================
st.subheader("💾 导出分析结果")

col_exp1, col_exp2 = st.columns(2)

with col_exp1:
    if st.button("📥 导出中位数统计汇总"):
        median_summary = pd.DataFrame({
            '指标': ['航空中位数', '航空均值', '航空MAD', '零售中位数', '零售均值', '零售MAD'],
            '值': [f"{aviation_stats['median']:,.0f}", f"{aviation_stats['mean']:,.0f}", f"{aviation_stats['mad']:,.0f}",
                   f"{retail_stats['median']:,.0f}", f"{retail_stats['mean']:,.0f}", f"{retail_stats['mad']:,.0f}"]
        })
        median_summary.to_excel(os.path.join(OUTPUT_DIR, 'median_summary.xlsx'), index=False)
        st.success(f"✅ 已导出: `output/correlation/median_summary.xlsx`")

with col_exp2:
    if st.button("📊 导出所有中位数图表"):
        import zipfile
        zip_path = os.path.join(OUTPUT_DIR, 'median_analysis_report.zip')
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for f in os.listdir(OUTPUT_DIR):
                if f.endswith('.png') and 'median' in f.lower():
                    zipf.write(os.path.join(OUTPUT_DIR, f), arcname=f)
        st.success(f"✅ 已打包: `output/correlation/median_analysis_report.zip`")
        with open(zip_path, 'rb') as f:
            st.download_button("⬇️ 点击下载ZIP", f, file_name='median_analysis_report.zip', mime='application/zip')

# ================= 页脚 =================
st.markdown("---")
st.markdown("*🎯 中位数核心价值: 抗极端值 · 反映典型水平 · 稳健趋势判断*")
st.markdown(f"*📁 所有输出已保存至: `{os.path.abspath(OUTPUT_DIR)}`*")