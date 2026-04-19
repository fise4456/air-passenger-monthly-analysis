import pandas as pd
import os

print("🔍 数据文件诊断工具")
print("=" * 50)

# 检查文件路径
data_files = {
    "航空数据": "data/air_passengers_month_data.xlsx",
    "零售数据": "data/retail_sales_month_data.xlsx"
}

for name, path in data_files.items():
    print(f"\n📁 检查 {name}:")
    print(f"   路径: {path}")
    print(f"   存在: {os.path.exists(path)}")
    
    if os.path.exists(path):
        try:
            # 尝试读取
            if path.endswith('.xlsx'):
                df = pd.read_excel(path, engine='openpyxl')
            else:
                df = pd.read_csv(path, encoding='utf-8-sig')
            
            print(f"   ✅ 读取成功！")
            print(f"   行数: {len(df)}")
            print(f"   列名: {list(df.columns)}")
            print(f"   前3行预览:")
            print(df.head(3))
            
        except Exception as e:
            print(f"   ❌ 读取失败: {str(e)}")
    else:
        print(f"   ❌ 文件不存在！")
        # 列出 data 文件夹下的所有文件
        if os.path.exists('data'):
            all_files = os.listdir('data')
            print(f"   💡 data 文件夹中的文件: {all_files}")