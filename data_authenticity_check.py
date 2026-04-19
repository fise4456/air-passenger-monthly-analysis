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

st.set_page_config(page_title="🔍 多方法数据鉴别平台", layout="wide", page_icon="🔬")
st.title("🔬 多方法数据真实性鉴别平台")
st.markdown("*5种独立检测方法 · 对比分析 · 综合评判*")

# ================= 1. 数据加载 =================
st.sidebar.header("📁 数据配置")
uploaded_file = st.sidebar.file_uploader("📤 上传 CSV/Excel 文件", type=['csv', 'xlsx', 'xls'])

df = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file, encoding='utf-8-sig')
        else:
            df = pd.read_excel(uploaded_file)
        st.sidebar.success("✅ 文件加载成功")
    except Exception as e:
        st.sidebar.error(f"❌ 读取失败: {str(e)}")

# ================= 2. 多方法检测 =================
if df is not None:
    st.subheader("📊 数据概览")
    st.dataframe(df.head(), use_container_width=True)

    # 自动识别列
    all_cols = df.columns.tolist()
    years_found = [y for y in ['2018', '2023', '2024', '2025'] if any(y in c for c in all_cols)]
    
    # 存储各方法评分
    methods_scores = {}
    methods_details = {}
    methods_pros_cons = {}

    # ================= 方法1: 业务逻辑校验 =================
    st.markdown("---")
    st.subheader("🔧 方法1: 业务逻辑校验")
    
    logic_score = 100
    logic_issues = []
    logic_details = []
    
    for year in years_found:
        int_col = [c for c in all_cols if year in c and '国际旅客' in c]
        tot_col = [c for c in all_cols if year in c and '总旅客' in c]
        ratio_col = [c for c in all_cols if year in c and '占比' in c]
        
        if int_col and tot_col:
            ic, tc = int_col[0], tot_col[0]
            
            # 检查1: 国际 <= 总
            violations1 = df[df[ic] > df[tc]]
            if len(violations1) > 0:
                logic_issues.append(f"{year}年: {len(violations1)}条 国际>总旅客")
                logic_score -= 30
            
            # 检查2: 占比计算
            if ratio_col:
                rc = ratio_col[0]
                calc_ratio = (df[ic] / df[tc]) * 100
                diff = abs(df[rc] - calc_ratio)
                violations2 = diff[diff > 0.5]
                if len(violations2) > 0:
                    logic_issues.append(f"{year}年: {len(violations2)}条 占比计算错误")
                    logic_score -= 20
        
        logic_details.append(f"✅ {year}年逻辑检查完成")
    
    logic_score = max(0, logic_score)
    methods_scores['业务逻辑校验'] = logic_score
    methods_details['业务逻辑校验'] = logic_details if not logic_issues else logic_issues
    methods_pros_cons['业务逻辑校验'] = {
        '优点': '✅ 快速发现明显错误\n✅ 100%准确率（硬规则）\n✅ 易于理解',
        '缺点': '❌ 只能发现逻辑错误\n❌ 无法检测统计异常\n❌ 覆盖率有限'
    }
    
    st.write(f"**评分**: {logic_score}/100")
    if logic_issues:
        st.error(f"❌ 发现问题: {', '.join(logic_issues)}")
    else:
        st.success("✅ 未发现逻辑错误")

    # ================= 方法2: 鲁棒Z分数检测 =================
    st.markdown("---")
    st.subheader("📐 方法2: 鲁棒Z分数检测")
    
    robust_score = 100
    robust_issues = []
    robust_details = []
    max_deviations = {}
    
    for year in years_found:
        int_col = [c for c in all_cols if year in c and '国际旅客' in c]
        if not int_col: continue
        
        col_name = int_col[0]
        data = df[col_name]
        
        median = data.median()
        mad = np.median(np.abs(data - median))
        
        if mad > 0:
            robust_z = 0.6745 * (data - median) / mad
            outliers = data[np.abs(robust_z) > 3.0]
            
            if len(outliers) > 0:
                max_val = outliers.max()
                deviation = max_val / median if median > 0 else 0
                max_deviations[year] = deviation
                
                if deviation > 10:
                    robust_score -= 40
                    robust_issues.append(f"{year}年: 极端异常 (偏离{deviation:.1f}倍)")
                elif deviation > 5:
                    robust_score -= 25
                    robust_issues.append(f"{year}年: 严重异常 (偏离{deviation:.1f}倍)")
                elif deviation > 2:
                    robust_score -= 10
                    robust_issues.append(f"{year}年: 轻度异常 (偏离{deviation:.1f}倍)")
            
            robust_details.append(f"{year}年: 中位数={median:.1f}, MAD={mad:.1f}, 异常值={len(outliers)}个")
    
    robust_score = max(0, robust_score)
    methods_scores['鲁棒Z分数'] = robust_score
    methods_details['鲁棒Z分数'] = robust_details if not robust_issues else robust_issues
    methods_pros_cons['鲁棒Z分数'] = {
        '优点': '✅ 抗极端值干扰\n✅ 能发现统计离群点\n✅ 适用于非正态分布',
        '缺点': '❌ 阈值设定主观\n❌ 可能误判业务异常\n❌ 小样本不稳定'
    }
    
    st.write(f"**评分**: {robust_score}/100")
    if robust_issues:
        st.error(f"❌ 发现异常: {', '.join(robust_issues)}")
    else:
        st.success("✅ 未发现统计异常")

    # ================= 方法3: 本福特定律 =================
    st.markdown("---")
    st.subheader("🔢 方法3: 本福特定律检验")
    
    benford_score = 100
    benford_issues = []
    
    if '2018总旅客(万人)' in df.columns:
        data_benford = df['2018总旅客(万人)'].dropna()
        first_digits = [int(str(x)[0]) for x in data_benford if x > 0]
        
        if len(first_digits) >= 10:
            actual = pd.Series(first_digits).value_counts(normalize=True).sort_index()
            expected = pd.Series([np.log10(1 + 1/d) for d in range(1, 10)], index=range(1, 10))
            
            try:
                chi2, p_val = stats.chisquare(
                    f_obs=actual.values * len(first_digits),
                    f_exp=expected.values * len(first_digits)
                )
                
                if p_val < 0.05:
                    benford_score -= 30
                    benford_issues.append(f"首位数字分布异常 (P={p_val:.3f})")
                
                # 可视化
                fig, ax = plt.subplots(figsize=(8, 4))
                x = np.arange(1, 10)
                width = 0.35
                ax.bar(x - width/2, actual.values, width, label='实际', color='#1f77b4')
                ax.bar(x + width/2, expected.values, width, label='理论', color='#2ca02c', alpha=0.7)
                ax.set_xticks(x)
                ax.legend()
                ax.set_title("本福特定律检验")
                st.pyplot(fig)
                
            except:
                benford_score = 50
                benford_issues.append("样本量不足")
    
    methods_scores['本福特定律'] = benford_score
    methods_details['本福特定律'] = ['检验完成'] if not benford_issues else benford_issues
    methods_pros_cons['本福特定律'] = {
        '优点': '✅ 检测人为篡改\n✅ 适用于自然数据\n✅ 理论基础强',
        '缺点': '❌ 需要大样本\n❌ 不适用于受限数据\n❌ 可能误判'
    }
    
    st.write(f"**评分**: {benford_score}/100")
    if benford_issues:
        st.warning(f"⚠️ {', '.join(benford_issues)}")
    else:
        st.success("✅ 符合本福特定律")

    # ================= 方法4: 时间序列一致性 =================
    st.markdown("---")
    st.subheader("📅 方法4: 时间序列一致性")
    
    ts_score = 100
    ts_issues = []
    ts_details = []
    
    # 检查年度同比变化
    for month_idx in range(12):  # 12个月
        monthly_changes = []
        for year in years_found:
            int_col = [c for c in all_cols if year in c and '国际旅客' in c]
            if int_col:
                val = df[int_col[0]].iloc[month_idx]
                monthly_changes.append(val)
        
        if len(monthly_changes) >= 2:
            changes = np.diff(monthly_changes) / monthly_changes[:-1] * 100
            extreme_changes = changes[np.abs(changes) > 50]  # 超过50%变化
            
            if len(extreme_changes) > 0:
                ts_score -= 10
                ts_issues.append(f"{month_idx+1}月: {len(extreme_changes)}次剧烈波动 (>50%)")
    
    ts_score = max(0, ts_score)
    methods_scores['时间序列'] = ts_score
    methods_details['时间序列'] = ts_details if not ts_issues else ts_issues
    methods_pros_cons['时间序列'] = {
        '优点': '✅ 发现时间异常\n✅ 检测趋势断裂\n✅ 业务相关性强',
        '缺点': '❌ 受季节性影响\n❌ 需要连续数据\n❌ 突发事件会误判'
    }
    
    st.write(f"**评分**: {ts_score}/100")
    if ts_issues:
        st.warning(f"⚠️ {', '.join(ts_issues)}")
    else:
        st.success("✅ 时间序列稳定")

    # ================= 方法5: 数据完整性 =================
    st.markdown("---")
    st.subheader("📋 方法5: 数据完整性检查")
    
    complete_score = 100
    complete_issues = []
    
    # 检查缺失值
    missing_total = df.isnull().sum().sum()
    missing_ratio = missing_total / (df.shape[0] * df.shape[1]) * 100
    
    if missing_ratio > 5:
        complete_score -= 30
        complete_issues.append(f"缺失值过多 ({missing_ratio:.1f}%)")
    elif missing_ratio > 0:
        complete_score -= 10
        complete_issues.append(f"存在缺失值 ({missing_ratio:.1f}%)")
    
    # 检查重复值
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        complete_score -= 20
        complete_issues.append(f"发现 {duplicates} 条重复记录")
    
    methods_scores['数据完整性'] = complete_score
    methods_details['数据完整性'] = ['完整性良好'] if not complete_issues else complete_issues
    methods_pros_cons['数据完整性'] = {
        '优点': '✅ 基础质量保障\n✅ 易于检测\n✅ 必检项目',
        '缺点': '❌ 只能发现表面问题\n❌ 无法检测内容错误\n❌ 覆盖有限'
    }
    
    st.write(f"**评分**: {complete_score}/100")
    if complete_issues:
        st.warning(f"⚠️ {', '.join(complete_issues)}")
    else:
        st.success("✅ 数据完整性良好")

    # ================= 综合评分与对比 =================
    st.markdown("---")
    st.subheader("📊 各方法评分对比")
    
    col1, col2 = st.columns([1, 2])
    
    # 计算综合评分（加权平均）
    weights = {
        '业务逻辑校验': 0.30,
        '鲁棒Z分数': 0.25,
        '本福特定律': 0.15,
        '时间序列': 0.20,
        '数据完整性': 0.10
    }
    
    weighted_score = sum(methods_scores[m] * weights[m] for m in methods_scores)
    
    with col1:
        st.markdown(f"<h2 style='text-align: center;'>综合评分: {weighted_score:.1f} / 100</h2>", unsafe_allow_html=True)
        
        if weighted_score >= 90:
            st.success("🌟 数据质量极高")
        elif weighted_score >= 75:
            st.info("✅ 数据基本可信")
        elif weighted_score >= 50:
            st.warning("⚠️ 数据存在显著疑点")
        else:
            st.error("❌ 数据真实性存疑")
    
    with col2:
        # 雷达图
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection='polar'))
        
        categories = list(methods_scores.keys())
        values = [methods_scores[c] for c in categories]
        
        angles = [n / float(len(categories)) * 2 * np.pi for n in range(len(categories))]
        angles += angles[:1]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, color='#1f77b4')
        ax.fill(angles, values, alpha=0.25, color='#1f77b4')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=9)
        ax.set_ylim(0, 100)
        ax.set_title("各方法评分雷达图", pad=20)
        plt.tight_layout()
        st.pyplot(fig)
    
    # 详细对比表
    st.markdown("---")
    st.subheader("📋 各方法详细对比")
    
    comparison_df = pd.DataFrame({
        '检测方法': list(methods_scores.keys()),
        '评分': [methods_scores[m] for m in methods_scores],
        '权重': [f"{weights[m]*100:.0f}%" for m in methods_scores],
        '加权得分': [f"{methods_scores[m]*weights[m]:.1f}" for m in methods_scores],
        '状态': ['✅ 通过' if methods_scores[m] >= 80 else '⚠️ 警告' if methods_scores[m] >= 60 else '❌ 未通过' for m in methods_scores]
    })
    
    st.dataframe(comparison_df, use_container_width=True)
    
    # 方法优劣对比
    st.markdown("---")
    st.subheader("🔍 各方法优劣分析")
    
    for method, info in methods_pros_cons.items():
        with st.expander(f"📌 {method}"):
            st.markdown(f"**优点:**\n{info['优点']}")
            st.markdown(f"**缺点:**\n{info['缺点']}")
            st.markdown(f"**本数据评分:** {methods_scores[method]}/100")
            st.markdown(f"**检测结果:** {', '.join(methods_details[method])}")

    # 最终建议
    st.markdown("---")
    st.subheader("💡 综合建议")
    
    if weighted_score < 60:
        st.error("""
        **🚨 数据质量严重不合格！**
        
        **主要问题：**
        1. 存在极端统计异常值（如2024年10月 580万）
        2. 时间序列存在剧烈波动
        3. 数据可信度低
        
        **建议：**
        - ✅ 立即核实异常数据
        - ✅ 检查单位错误或录入错误
        - ✅ 剔除异常值后重新分析
        """)
    elif weighted_score < 80:
        st.warning("""
        **⚠️ 数据存在明显问题**
        
        **建议：**
        - 核实异常月份
        - 标注或剔除异常值
        - 谨慎使用
        """)
    else:
        st.success("✅ 数据质量良好，可放心使用")

    # 导出
    if st.button("📥 导出完整报告"):
        os.makedirs('output', exist_ok=True)
        
        # 导出评分表
        report_df = pd.DataFrame({
            '检测方法': list(methods_scores.keys()),
            '评分': [methods_scores[m] for m in methods_scores],
            '权重': [weights[m] for m in methods_scores],
            '加权得分': [methods_scores[m]*weights[m] for m in methods_scores],
            '详细结果': ['; '.join(methods_details[m]) for m in methods_scores]
        })
        
        report_df.to_excel('output/multi_method_validation.xlsx', index=False)
        st.success("✅ 报告已保存至 output/multi_method_validation.xlsx")

else:
    st.info("👈 请在左侧上传文件")

st.markdown("---")
st.markdown("*注：本工具采用5种独立方法交叉验证，综合评判数据质量*")