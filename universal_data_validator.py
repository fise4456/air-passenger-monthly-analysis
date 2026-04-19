import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# --- 中文字体设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei'] 
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title="🌐 通用数据真实性鉴别平台", layout="wide", page_icon="🔍")
st.title("🌐 智能自适应数据真实性鉴别平台")
st.markdown("*自动识别数据结构 · 排除时间列干扰 · 多维度评分*")

# ================= 1. 数据加载与结构识别 =================
st.sidebar.header("📁 数据配置")
uploaded_file = st.sidebar.file_uploader("📤 上传任意 Excel/CSV 文件", type=['csv', 'xlsx', 'xls'])

df = None
structure_type = None
numeric_cols = []

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file, encoding='utf-8-sig')
        else:
            df = pd.read_excel(uploaded_file)
        
        # 自动清理列名空格
        df.columns = [str(c).strip() for c in df.columns]
        st.sidebar.success("✅ 文件加载成功")
        
        # ================= 关键修复：过滤非数值分析列 =================
        # 1. 提取所有数值列
        all_numeric = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # 2. 定义需要排除的关键词（时间/日期/索引列）
        exclude_keywords = ['month', 'date', 'time', 'year', 'index', 'no', 'number', '月份', '日期', '序号']
        
        # 3. 过滤：如果列名包含上述关键词，则不作为数值数据进行分析
        numeric_cols = []
        for col in all_numeric:
            is_time_col = any(kw in col.lower() for kw in exclude_keywords)
            if not is_time_col:
                numeric_cols.append(col)
        
        # 结构识别
        if len(numeric_cols) >= 4:
            structure_type = "矩阵结构 (Matrix)"
        else:
            structure_type = "时间序列 (TimeSeries)"
            
        st.sidebar.info(f"🧠 智能识别结果: **{structure_type}**")
        st.sidebar.info(f"📊 待分析数值列: **{', '.join(numeric_cols[:3])}...**")
        
    except Exception as e:
        st.sidebar.error(f"❌ 读取失败: {str(e)}")

# ================= 2. 智能检测引擎 =================
if df is not None and structure_type:
    st.subheader("📊 数据概览")
    st.dataframe(df.head(), use_container_width=True)
    
    methods_scores = {}
    methods_details = {}
    methods_pros_cons = {}

    # ================= 方法 1: 业务逻辑校验 (自适应) =================
    st.markdown("---")
    st.subheader("🔧 方法 1: 自适应业务逻辑校验")
    
    logic_score = 100
    logic_issues = []
    
    if structure_type == "矩阵结构 (Matrix)":
        st.markdown("*检测到多维数据，启动逻辑一致性检查 (如：部分 < 整体)*")
        
        # 仅针对非排除列进行逻辑检查
        data_cols = numeric_cols 
        
        for col in data_cols:
            # 检查占比列合理性
            if '占比' in col or '%' in col or 'rate' in col.lower():
                outliers = df[col][(df[col] < 0) | (df[col] > 100)]
                if len(outliers) > 0:
                    logic_issues.append(f"❌ 列 `{col}` 存在占比数值异常 (<0 或 >100)")
                    logic_score -= 20
            
            # 检查部分是否大于整体
            for target_col in data_cols:
                if '总' in target_col and col != target_col:
                    if df[col].max() > df[target_col].max() * 1.05:
                         logic_issues.append(f"❌ `{col}` 的最大值超过了 `{target_col}`，逻辑不合理")
                         logic_score -= 20
                         break

    elif structure_type == "时间序列 (TimeSeries)":
        st.markdown("*检测到时间序列数据，启动趋势平滑度检查*")
        for col in numeric_cols:
            diffs = df[col].pct_change()
            extreme_drops = diffs[diffs < -0.8]
            if len(extreme_drops) > 0:
                logic_issues.append(f"⚠️ 列 `{col}` 存在多次断崖式下跌 (>80%)")
                logic_score -= 10
                
    if not logic_issues:
        logic_issues.append("✅ 未发现明显的逻辑硬伤")

    logic_score = max(0, logic_score)
    methods_scores['业务逻辑校验'] = logic_score
    methods_details['业务逻辑校验'] = logic_issues
    st.write(f"**评分**: {logic_score}/100")
    st.info("💡 " + "\n\n".join(logic_issues))

    # ================= 方法 2: 鲁棒 Z 分数 (通用) =================
    st.markdown("---")
    st.subheader("📐 方法 2: 鲁棒 Z 分数异常检测")
    st.markdown("*已自动排除时间列，仅检测业务数值*")
    
    robust_score = 100
    robust_details = []
    all_outliers_df = pd.DataFrame()
    
    # 遍历过滤后的数值列
    for col in numeric_cols:
        data = df[col].dropna()
        if len(data) < 5: continue
            
        median = data.median()
        mad = np.median(np.abs(data - median))
        
        if mad > 0:
            robust_z = 0.6745 * (data - median) / mad
            outlier_mask = np.abs(robust_z) > 3.5
            outliers = data[outlier_mask]
            
            if len(outliers) > 0:
                robust_score -= 10
                
                # 构建异常值详情 DataFrame
                outlier_info = pd.DataFrame({
                    '列名': col,
                    '行索引': outliers.index,
                    # 尝试获取对应的月份/时间信息
                    '时间/索引': df.loc[outliers.index, '月份'].values if '月份' in df.columns else (df.loc[outliers.index, 'Month'].values if 'Month' in df.columns else outliers.index),
                    '异常值': outliers.values,
                    '中位数': median,
                    '偏离倍数': (outliers.values / median).round(2),
                    '鲁棒 Z 分数': robust_z[outlier_mask].round(2)
                })
                all_outliers_df = pd.concat([all_outliers_df, outlier_info], ignore_index=True)
                robust_details.append(f"❌ 列 `{col}`: 发现 {len(outliers)} 个异常值")
    
    # 显示详细异常值表格
    if not all_outliers_df.empty:
        st.error(f"⚠️ **共发现 {len(all_outliers_df)} 个统计异常值**")
        
        # 排序
        all_outliers_df['Z 绝对值'] = all_outliers_df['鲁棒 Z 分数'].abs()
        all_outliers_df = all_outliers_df.sort_values('Z 绝对值', ascending=False)
        
        display_cols = ['列名', '时间/索引', '异常值', '中位数', '偏离倍数', '鲁棒 Z 分数', 'Z 绝对值']
        
        st.markdown("### 📋 异常值详细列表（按异常程度排序）")
        try:
            styled_df = all_outliers_df[display_cols].style.format({
                '异常值': '{:.1f}',
                '中位数': '{:.1f}',
                '偏离倍数': '{:.2f}倍',
                '鲁棒 Z 分数': '{:+.2f}',
                'Z 绝对值': '{:.2f}'
            }).background_gradient(subset=['Z 绝对值'], cmap='RdYlGn_r')
            st.dataframe(styled_df, use_container_width=True, height=300)
        except Exception:
            st.dataframe(all_outliers_df[display_cols], use_container_width=True, height=300)
        
        # 高亮极端异常
        extreme_outliers = all_outliers_df[all_outliers_df['Z 绝对值'] > 10]
        if len(extreme_outliers) > 0:
            st.error(f"🚨 **发现 {len(extreme_outliers)} 个极端异常值 (|Z| > 10)**，建议立即核实！")
            for idx, row in extreme_outliers.iterrows():
                st.markdown(f"- **{row['列名']}** ({row['时间/索引']}): {row['异常值']:.1f} (偏离中位数 **{row['偏离倍数']:.1f}倍**)")
        
        # 可视化
        st.markdown("### 📊 异常值分布可视化")
        fig, ax = plt.subplots(figsize=(10, 6))
        for col_name in all_outliers_df['列名'].unique():
            col_data = all_outliers_df[all_outliers_df['列名'] == col_name]
            ax.scatter(col_data['时间/索引'], col_data['异常值'], 
                      s=col_data['Z 绝对值']*20, 
                      label=col_name, alpha=0.7, edgecolors='red', linewidth=2)
        
        ax.set_xlabel('时间/索引', fontsize=11)
        ax.set_ylabel('异常值', fontsize=11)
        ax.set_title('异常值分布图', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig)
        
    else:
        robust_details.append("✅ 所有数值列分布正常，无统计离群点")
        st.success("✅ 未发现异常值")

    robust_score = max(0, robust_score)
    methods_scores['鲁棒 Z 分数'] = robust_score
    methods_details['鲁棒 Z 分数'] = robust_details
    st.write(f"**评分**: {robust_score}/100")

    # ================= 方法 3: 数据完整性 =================
    st.markdown("---")
    st.subheader("📋 方法 3: 数据完整性与规范性")
    complete_score = 100
    complete_issues = []
    missing = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    if total_cells > 0 and missing/total_cells > 0.01:
        complete_issues.append(f"❌ 存在 {missing} 个缺失值")
        complete_score -= 20
    if not complete_issues: complete_issues.append("✅ 数据完整")
    
    methods_scores['数据完整性'] = complete_score
    methods_details['数据完整性'] = complete_issues
    st.write(f"**评分**: {complete_score}/100")

    # ================= 综合报告 =================
    st.markdown("---")
    st.subheader("📊 综合鉴别报告")
    
    col1, col2 = st.columns([1, 2])
    
    weights = {'业务逻辑校验': 0.40, '鲁棒 Z 分数': 0.40, '数据完整性': 0.20}
    weighted_score = sum(methods_scores[m] * weights[m] for m in methods_scores if m in methods_scores)
    
    with col1:
        st.markdown(f"<h2 style='text-align: center;'>综合评分: {weighted_score:.1f} / 100</h2>", unsafe_allow_html=True)
        if weighted_score >= 75: st.success("✅ 数据基本可信")
        else: st.error("❌ 数据不可信")

    with col2:
        fig, ax = plt.subplots(figsize=(8, 4))
        methods = list(methods_scores.keys())
        scores = [methods_scores[m] for m in methods]
        ax.bar(methods, scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_ylim(0, 100)
        plt.tight_layout()
        st.pyplot(fig)

    if st.button("📥 导出报告"):
        os.makedirs('output', exist_ok=True)
        report = pd.DataFrame({
            '检测维度': list(methods_scores.keys()),
            '得分': [methods_scores[m] for m in methods_scores]
        })
        report.to_excel('output/general_validation_report.xlsx', index=False)
        st.success("✅ 报告已保存")

else:
    st.info("👈 请在左侧上传文件")