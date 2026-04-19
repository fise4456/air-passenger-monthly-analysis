import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
from sklearn.metrics import mean_absolute_percentage_error, r2_score

# 忽略非关键警告
warnings.filterwarnings('ignore')

# ================= 配置区 =================
DATA_PATH = 'data/air_passengers_month_data.xlsx'
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 中文字体设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="✈️ 航空旅客智能分析平台", layout="wide", page_icon="✈️")
st.title("✈️ 航空旅客月度智能分析平台")
st.markdown("*数据驱动决策 · 精准预测未来*")

# ================= 1. 数据加载模块 =================
@st.cache_data(ttl=300)
def load_data():
    """智能加载数据，支持CSV/XLSX，自动解析日期"""
    if not os.path.exists(DATA_PATH):
        st.error(f"❌ 未找到数据文件: `{DATA_PATH}`")
        return None
    
    file_ext = os.path.splitext(DATA_PATH)[1].lower()
    
    try:
        if file_ext == '.xlsx':
            df = pd.read_excel(DATA_PATH, engine='openpyxl')
        else:
            df = pd.read_csv(DATA_PATH, encoding='utf-8-sig' if os.path.getsize(DATA_PATH) < 100000 else 'gbk')
    except Exception as e:
        st.error(f"❌ 读取文件失败: {str(e)}")
        return None
    
    # 智能识别列名
    date_candidates = [c for c in df.columns if str(c).lower() in ['month', 'months', 'date', '时间', '月份', '年月']]
    value_candidates = [c for c in df.columns if str(c).lower() in ['passenger', 'passengers', '旅客', '数量', 'count', 'volume']]
    
    if not date_candidates or not value_candidates:
        st.error("❌ 无法识别日期列或数值列，请确保列名为: Month/时间 和 Passengers/旅客")
        return None
    
    date_col, value_col = date_candidates[0], value_candidates[0]
    st.info(f"📄 识别: 日期列=`{date_col}`, 数值列=`{value_col}`, 共 `{len(df)}` 条记录")
    
    # 解析 YYYYMM / YYYY-MM / Excel日期
    def parse_date(val):
        if pd.isna(val): return pd.NaT
        if isinstance(val, pd.Timestamp): return val
        try:
            val_str = str(int(float(val))) if str(val).replace('.','').isdigit() else str(val).strip()
            if len(val_str) == 6 and val_str.isdigit():  # YYYYMM
                return pd.Timestamp(year=int(val_str[:4]), month=int(val_str[4:]), day=1)
            return pd.to_datetime(val)
        except:
            return pd.NaT
    
    df[date_col] = df[date_col].apply(parse_date)
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col)
    
    # 创建时间序列
    ts = df.set_index(date_col)[value_col]
    ts.index.name = 'date'
    ts.name = 'passengers'
    
    return ts, df

# 加载数据
result = load_data()
if result is None:
    st.stop()
ts, raw_df = result

# ================= 侧边栏配置 =================
st.sidebar.header("⚙️ 分析配置")
forecast_months = st.sidebar.slider("📅 预测月数", 1, 36, 12)
model_choice = st.sidebar.radio("🔮 预测模型", 
    ["Holt-Winters (季节性)", "ARIMA (自回归)", "Linear (线性趋势)"], 
    index=0)
show_confidence = st.sidebar.checkbox("📊 显示95%置信区间", value=True)
st.sidebar.markdown("---")
st.sidebar.info("💡 提示:\n- 数据≥24月: 启用季节性模型\n- 置信区间: 显示预测不确定性\n- 多模型: 自动对比选择最优")

# ================= 2. 数据概览 =================
st.subheader("📊 数据概览")
col1, col2, col3, col4 = st.columns(4)
col1.metric("总月份", f"{len(ts)} 月")
col2.metric("时间跨度", f"{ts.index.min().strftime('%Y-%m')} ~ {ts.index.max().strftime('%Y-%m')}")
col3.metric("均值", f"{ts.mean():,.0f}")
col4.metric("标准差", f"{ts.std():,.0f}")

with st.expander("🔍 查看原始数据 & 统计"):
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.dataframe(ts.reset_index().tail(24), use_container_width=True, height=300)
    with col_b:
        st.write("**描述性统计**")
        st.write(ts.describe().round(2))

# ================= 3. 同比/环比分析 =================
st.subheader("📈 同比/环比分析")
ts_df = ts.reset_index()
ts_df['year'] = ts_df['date'].dt.year
ts_df['month'] = ts_df['date'].dt.month

# 计算环比 (MoM) 和 同比 (YoY)
ts_df['mom'] = ts_df['passengers'].pct_change() * 100
ts_df['yoy'] = ts_df.groupby('month')['passengers'].pct_change() * 100

col_mom, col_yoy = st.columns(2)
with col_mom:
    fig_mom, ax_mom = plt.subplots(figsize=(8, 4))
    ax_mom.bar(ts_df['date'].tail(12), ts_df['mom'].tail(12), 
               color=['#2ecc71' if v>0 else '#e74c3c' for v in ts_df['mom'].tail(12)])
    ax_mom.axhline(0, color='gray', linestyle='--', alpha=0.3)
    ax_mom.set_title("近12月 环比变化 (%)", fontsize=12)
    ax_mom.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig_mom)
    fig_mom.savefig(os.path.join(OUTPUT_DIR, 'mom_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_mom)

with col_yoy:
    fig_yoy, ax_yoy = plt.subplots(figsize=(8, 4))
    valid_yoy = ts_df.dropna(subset=['yoy'])
    if len(valid_yoy) > 0:
        ax_yoy.bar(valid_yoy['date'].tail(12), valid_yoy['yoy'].tail(12),
                   color=['#2ecc71' if v>0 else '#e74c3c' for v in valid_yoy['yoy'].tail(12)])
        ax_yoy.axhline(0, color='gray', linestyle='--', alpha=0.3)
        ax_yoy.set_title("近12月 同比变化 (%)", fontsize=12)
        ax_yoy.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
    else:
        ax_yoy.text(0.5, 0.5, "数据不足计算同比", ha='center', va='center', transform=ax_yoy.transAxes)
        ax_yoy.set_title("同比变化 (%)", fontsize=12)
    plt.tight_layout()
    st.pyplot(fig_yoy)
    fig_yoy.savefig(os.path.join(OUTPUT_DIR, 'yoy_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_yoy)

# ================= 4. 异常值检测 =================
st.subheader("🚨 异常值检测 (3σ原则)")
z_scores = np.abs(stats.zscore(ts.dropna()))
outliers = ts[np.abs(z_scores) > 3]

if len(outliers) > 0:
    st.warning(f"⚠️ 检测到 `{len(outliers)}` 个异常值:")
    st.dataframe(outliers.reset_index().rename(columns={'passengers': '旅客量'}), use_container_width=True)
    
    fig_outlier, ax_outlier = plt.subplots(figsize=(10, 4))
    ax_outlier.plot(ts.index, ts.values, label='实际值', color='#1f77b4')
    ax_outlier.scatter(outliers.index, outliers.values, color='red', s=80, zorder=5, label='异常值', marker='x')
    ax_outlier.set_title("异常值标记", fontsize=14)
    ax_outlier.legend()
    ax_outlier.grid(True, alpha=0.3)
    ax_outlier.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig_outlier)
    fig_outlier.savefig(os.path.join(OUTPUT_DIR, 'outlier_detection.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_outlier)
else:
    st.success("✅ 未检测到显著异常值 (3σ原则)")

# ================= 5. 中位数基础分析（不依赖models） =================
st.subheader("📊 中位数基础分析 (稳健统计)")

median_val = ts.median()
mean_val = ts.mean()
mad = (ts - median_val).abs().median()  # 修复：手动计算MAD

col_med1, col_med2, col_med3, col_med4 = st.columns(4)
col_med1.metric("📈 均值", f"{mean_val:,.0f}", delta=f"{mean_val-median_val:+,.0f} vs 中位数")
col_med2.metric("📊 中位数", f"{median_val:,.0f}", delta="✅ 稳健指标", delta_color="normal")
col_med3.metric("📏 MAD", f"{mad:,.0f}", help="中位数绝对偏差：比标准差更抗异常值")
col_med4.metric("🔄 偏度", f"{stats.skew(ts.dropna()):.2f}", 
                help=">0: 右偏(长尾在高值) | <0: 左偏 | ≈0: 对称")

# 文字解读
if abs(mean_val - median_val) / median_val > 0.1:
    st.warning(f"⚠️ 均值与中位数差异 >10%，数据可能存在偏态或异常值影响，**建议优先参考中位数**")
else:
    st.success("✅ 均值与中位数接近，数据分布较对称")

# 历史数据 + 中位数趋势线
fig_med_hist, ax_med_hist = plt.subplots(figsize=(11, 5))
ax_med_hist.plot(ts.index, ts.values, 'o-', color='#1f77b4', markersize=3, linewidth=1.5, label='实际值', alpha=0.7)

# 滚动中位数（12个月窗口）
rolling_median = ts.rolling(window=12, min_periods=6).median()
ax_med_hist.plot(rolling_median.index, rolling_median.values, '-', color='#2ca02c', linewidth=3, label='12月滚动中位数')

# 全局中位数参考线
ax_med_hist.axhline(median_val, color='#d62728', linestyle='--', linewidth=2, label=f'全局中位数 ({median_val:,.0f})')

ax_med_hist.set_title("📈 历史数据 + 中位数趋势", fontsize=14, pad=12)
ax_med_hist.set_xlabel("时间")
ax_med_hist.set_ylabel("旅客人数")
ax_med_hist.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax_med_hist.xaxis.set_major_locator(mdates.YearLocator())
plt.xticks(rotation=45)
ax_med_hist.legend(loc='upper left')
ax_med_hist.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()

st.pyplot(fig_med_hist)
fig_med_hist.savefig(os.path.join(OUTPUT_DIR, 'median_trend_analysis.png'), dpi=300, bbox_inches='tight')
plt.close(fig_med_hist)
st.info(f"📁 中位数趋势图已保存: `output/median_trend_analysis.png`")

# 月度箱线图
ts_df = ts.reset_index()
ts_df['month_of_year'] = ts_df['date'].dt.month

st.markdown("**📅 按月份的中位数分布** (1-12月)")
fig_box_month, ax_box_month = plt.subplots(figsize=(10, 5))
ts_df.boxplot(column='passengers', by='month_of_year', ax=ax_box_month, patch_artist=True,
              boxprops=dict(facecolor='#1f77b4', color='#1f77b4'), medianprops=dict(color='red', linewidth=2))
ax_box_month.set_title("")
ax_box_month.set_xlabel("月份")
ax_box_month.set_ylabel("旅客人数")
ax_box_month.grid(True, axis='y', alpha=0.3)
plt.suptitle("")
plt.tight_layout()
st.pyplot(fig_box_month)
fig_box_month.savefig(os.path.join(OUTPUT_DIR, 'monthly_median_boxplot.png'), dpi=300, bbox_inches='tight')
plt.close(fig_box_month)

# ================= 6. 季节性分解 =================
st.subheader("🔄 季节性分解 (STL)")
if len(ts) >= 24:
    try:
        decomposition = seasonal_decompose(ts, model='additive', period=12, extrapolate_trend='freq')
        
        fig_decomp, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        decomposition.observed.plot(ax=axes[0], title='原始数据', color='#1f77b4')
        decomposition.trend.plot(ax=axes[1], title='趋势成分 (Trend)', color='#2ca02c')
        decomposition.seasonal.plot(ax=axes[2], title='季节成分 (Seasonal)', color='#ff7f0e')
        decomposition.resid.plot(ax=axes[3], title='残差成分 (Residual)', color='#d62728')
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        st.pyplot(fig_decomp)
        fig_decomp.savefig(os.path.join(OUTPUT_DIR, 'seasonal_decomposition.png'), dpi=300, bbox_inches='tight')
        plt.close(fig_decomp)
        
        # 季节性规律摘要
        seasonal_pattern = decomposition.seasonal.groupby(ts.index.month).mean()
        st.markdown("**📅 月度季节性规律** (数值越高表示该月通常旅客越多):")
        st.bar_chart(seasonal_pattern.sort_index())
        
    except Exception as e:
        st.warning(f"⚠️ 季节性分解失败: {str(e)}")
else:
    st.info("💡 季节性分解需要至少24个月数据")

# ================= 7. 多模型预测对比 =================
st.subheader("🔮 多模型预测对比")

# 数据分割：80%训练，20%验证
train_size = int(len(ts) * 0.8)
train, test = ts.iloc[:train_size], ts.iloc[train_size:]

models = {}  # ← 关键：在这里定义 models
results = {}

# --- 模型1: Holt-Winters ---
if len(ts) >= 24:
    try:
        hw_model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12)
        hw_fitted = hw_model.fit()
        hw_forecast = hw_fitted.forecast(forecast_months)
        hw_resid_std = hw_fitted.resid.std()
        hw_upper = hw_forecast + 1.96 * hw_resid_std
        hw_lower = hw_forecast - 1.96 * hw_resid_std
        
        hw_test_pred = hw_fitted.forecast(len(test))
        hw_mape = mean_absolute_percentage_error(test, hw_test_pred) * 100
        hw_r2 = r2_score(test, hw_test_pred)
        
        models['Holt-Winters'] = {'forecast': hw_forecast, 'upper': hw_upper, 'lower': hw_lower, 
                                  'mape': hw_mape, 'r2': hw_r2, 'model': hw_fitted}
        results['Holt-Winters'] = {'MAPE': f"{hw_mape:.2f}%", 'R²': f"{hw_r2:.4f}"}
    except Exception as e:
        st.warning(f"⚠️ Holt-Winters 拟合失败: {str(e)}")

# --- 模型2: ARIMA ---
try:
    arima_model = ARIMA(train, order=(1,1,1))
    arima_fitted = arima_model.fit()
    arima_forecast_res = arima_fitted.get_forecast(steps=forecast_months)
    arima_forecast = arima_forecast_res.predicted_mean
    arima_conf = arima_forecast_res.conf_int()
    
    arima_test_pred = arima_fitted.forecast(steps=len(test))
    arima_mape = mean_absolute_percentage_error(test, arima_test_pred) * 100
    arima_r2 = r2_score(test, arima_test_pred)
    
    models['ARIMA'] = {'forecast': arima_forecast, 'upper': arima_conf.iloc[:,1], 'lower': arima_conf.iloc[:,0],
                       'mape': arima_mape, 'r2': arima_r2, 'model': arima_fitted}
    results['ARIMA'] = {'MAPE': f"{arima_mape:.2f}%", 'R²': f"{arima_r2:.4f}"}
except Exception as e:
    st.warning(f"⚠️ ARIMA 拟合失败: {str(e)}")

# --- 模型3: 线性回归 ---
try:
    x = np.arange(len(train))
    slope, intercept, _, _, _ = stats.linregress(x, train.values)
    linear_forecast = intercept + slope * np.arange(len(train), len(train)+forecast_months)
    linear_index = pd.date_range(start=train.index[-1] + pd.offsets.MonthBegin(1), periods=forecast_months, freq='MS')
    linear_forecast = pd.Series(linear_forecast, index=linear_index)
    
    resid_std = np.std(train.values - (intercept + slope * x))
    linear_upper = linear_forecast + 1.96 * resid_std
    linear_lower = linear_forecast - 1.96 * resid_std
    
    test_x = np.arange(train_size, train_size+len(test))
    linear_test_pred = intercept + slope * test_x
    linear_mape = mean_absolute_percentage_error(test, linear_test_pred) * 100
    linear_r2 = r2_score(test, linear_test_pred)
    
    models['Linear'] = {'forecast': linear_forecast, 'upper': linear_upper, 'lower': linear_lower,
                        'mape': linear_mape, 'r2': linear_r2}
    results['Linear'] = {'MAPE': f"{linear_mape:.2f}%", 'R²': f"{linear_r2:.4f}"}
except Exception as e:
    st.warning(f"⚠️ 线性模型 拟合失败: {str(e)}")

# 显示模型对比表格
if results:
    st.markdown("**📊 模型性能对比** (基于后20%数据验证):")
    st.dataframe(pd.DataFrame(results).T, use_container_width=True)
    
    if 'MAPE' in list(results.values())[0]:
        best_model = min(results.keys(), key=lambda x: float(results[x]['MAPE'].strip('%')))
        st.success(f"🏆 推荐模型: **{best_model}** (MAPE最低)")

# 绘制预测对比图
if model_choice in models:
    m = models[model_choice]
    fig_pred, ax_pred = plt.subplots(figsize=(12, 6))
    
    hist_plot = ts.tail(36)
    ax_pred.plot(hist_plot.index, hist_plot.values, 'o-', color='#1f77b4', linewidth=2, label='历史数据', markersize=4)
    ax_pred.plot(m['forecast'].index, m['forecast'].values, 's--', color='#d62728', linewidth=2, 
                label=f'{model_choice} 预测', markersize=4)
    
    if show_confidence and 'upper' in m and 'lower' in m:
        ax_pred.fill_between(m['forecast'].index, m['lower'], m['upper'], color='#d62728', alpha=0.2, label='95% 置信区间')
    
    ax_pred.set_title(f"✈️ 航空旅客预测 - {model_choice}", fontsize=16, pad=15)
    ax_pred.set_xlabel("时间", fontsize=12)
    ax_pred.set_ylabel("旅客人数", fontsize=12)
    ax_pred.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax_pred.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45, ha='right')
    ax_pred.legend(loc='upper left')
    ax_pred.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    st.pyplot(fig_pred)
    fig_pred.savefig(os.path.join(OUTPUT_DIR, f'forecast_{model_choice.split()[0]}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_pred)
    st.success(f"📁 预测图已保存: `output/forecast_{model_choice.split()[0]}.png`")
    
    # 预测数值明细
    with st.expander("📋 查看预测数值明细"):
        forecast_df = pd.DataFrame({
            '预测月份': m['forecast'].index.strftime('%Y-%m'),
            '预测值': m['forecast'].values.round(1),
        })
        if show_confidence and 'upper' in m:
            forecast_df['下限(95%)'] = m['lower'].values.round(1)
            forecast_df['上限(95%)'] = m['upper'].values.round(1)
        st.dataframe(forecast_df, use_container_width=True)

# ================= 8. 中位数预测对比（移到这里，依赖models） =================
if model_choice in models:
    st.subheader("🔮 预测值与历史中位数对比")
    
    m = models[model_choice]
    forecast_median_ratio = m['forecast'] / median_val * 100
    
    fig_comp, ax_comp = plt.subplots(figsize=(10, 5))
    
    ax_comp.axhline(100, color='gray', linestyle='--', linewidth=1.5, label='历史中位数基准 (100%)')
    ax_comp.plot(forecast_median_ratio.index, forecast_median_ratio.values, 
                's-', color='#d62728', linewidth=2, markersize=5, label='预测值 / 历史中位数 (%)')
    ax_comp.fill_between(forecast_median_ratio.index, 80, 120, color='green', alpha=0.1, label='正常波动区间 (±20%)')
    
    ax_comp.set_title(f"📊 预测相对历史中位数的偏离度 - {model_choice}", fontsize=14, pad=12)
    ax_comp.set_xlabel("预测时间")
    ax_comp.set_ylabel("相对于历史中位数的百分比 (%)")
    ax_comp.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    ax_comp.legend(loc='best')
    ax_comp.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    st.pyplot(fig_comp)
    fig_comp.savefig(os.path.join(OUTPUT_DIR, 'forecast_vs_median.png'), dpi=300, bbox_inches='tight')
    plt.close(fig_comp)
    
    latest_ratio = forecast_median_ratio.iloc[-1]
    if latest_ratio > 120:
        st.warning(f"⚠️ 末期预测值 ({m['forecast'].iloc[-1]:,.0f}) 比历史中位数高 {latest_ratio-100:.1f}%，需关注是否超预期增长")
    elif latest_ratio < 80:
        st.warning(f"⚠️ 末期预测值 ({m['forecast'].iloc[-1]:,.0f}) 比历史中位数低 {100-latest_ratio:.1f}%，需关注是否需求疲软")
    else:
        st.success(f"✅ 末期预测值在历史中位数 ±20% 合理区间内")

# ================= 9. 残差分析 =================
if model_choice in models and 'model' in models[model_choice]:
    st.subheader("🔬 模型诊断 - 残差分析")
    model_obj = models[model_choice]['model']
    
    if hasattr(model_obj, 'resid'):
        resid = model_obj.resid.dropna()
        
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            fig_r1, ax_r1 = plt.subplots(figsize=(6, 4))
            ax_r1.plot(resid.index, resid.values, 'o-', color='#7f7f7f', markersize=3)
            ax_r1.axhline(0, color='red', linestyle='--', alpha=0.5)
            ax_r1.set_title("残差时序图", fontsize=12)
            ax_r1.set_xlabel("时间")
            ax_r1.set_ylabel("残差")
            ax_r1.grid(True, alpha=0.3)
            ax_r1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig_r1)
            plt.close(fig_r1)
        
        with col_r2:
            fig_r2, ax_r2 = plt.subplots(figsize=(6, 4))
            ax_r2.hist(resid.values, bins=20, edgecolor='black', alpha=0.7, color='#1f77b4')
            ax_r2.axvline(resid.mean(), color='red', linestyle='--', label=f'均值: {resid.mean():.1f}')
            ax_r2.set_title("残差分布直方图", fontsize=12)
            ax_r2.set_xlabel("残差值")
            ax_r2.set_ylabel("频数")
            ax_r2.legend()
            ax_r2.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_r2)
            plt.close(fig_r2)
        
        _, p_value = stats.normaltest(resid.dropna())
        if p_value > 0.05:
            st.success("✅ 残差通过正态性检验 (p>0.05)，模型假设合理")
        else:
            st.warning("⚠️ 残差未通过正态性检验，预测区间可能略有偏差")

# ================= 10. 导出功能 =================
st.subheader("💾 导出结果")
col_exp1, col_exp2 = st.columns(2)

with col_exp1:
    if st.button("📥 导出预测结果为 Excel"):
        if 'forecast_df' in locals():
            export_df = forecast_df.copy()
            export_df['数据来源'] = model_choice
            export_df['导出时间'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
            
            try:
                with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'forecast_result.xlsx'), engine='openpyxl') as writer:
                    export_df.to_excel(writer, sheet_name='预测结果', index=False)
                    summary = pd.DataFrame({
                        '指标': ['总数据月数', '时间范围', '使用模型', '预测月数', 'MAPE', 'R²'],
                        '值': [len(ts), f"{ts.index.min().strftime('%Y-%m')}~{ts.index.max().strftime('%Y-%m')}", 
                              model_choice, forecast_months, 
                              models[model_choice].get('mape', 'N/A'), 
                              models[model_choice].get('r2', 'N/A')]
                    })
                    summary.to_excel(writer, sheet_name='分析摘要', index=False)
                st.success(f"✅ 已导出: `output/forecast_result.xlsx`")
            except Exception as e:
                st.error(f"❌ 导出失败: {str(e)}")
        else:
            st.error("❌ 无可导出的预测数据")

with col_exp2:
    if st.button("📦 打包所有图表 (ZIP)"):
        import zipfile
        zip_path = os.path.join(OUTPUT_DIR, 'analysis_report.zip')
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for f in os.listdir(OUTPUT_DIR):
                if f.endswith('.png'):
                    zipf.write(os.path.join(OUTPUT_DIR, f), arcname=f)
        st.success(f"✅ 已打包: `output/analysis_report.zip`")
        with open(zip_path, 'rb') as f:
            st.download_button("⬇️ 点击下载ZIP", f, file_name='analysis_report.zip', mime='application/zip')

# ================= 页脚 =================
st.markdown("---")
st.markdown("*🔧 技术支持: 数据自动提取 · 多模型预测 · 置信区间 · 季节性分解 · 异常检测 · 中位数分析*")
st.markdown(f"*📁 所有输出已保存至: `{os.path.abspath(OUTPUT_DIR)}`*")