#!/usr/bin/env python3
"""
Bilgisayar Bilimleri Tez Analizi
BERTopic ile Türkiye'deki CS Tezlerinin Analizi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import Counter
import re
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Türkçe karakterler için
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# Veri yükleme
print("Veri setleri yükleniyor...")
data_df = pd.read_csv('DATA.csv')
temporal_df = pd.read_csv('temporal_analysis.csv')
topic_info_df = pd.read_csv('topic_info.csv')
bertopic_results_df = pd.read_csv('bertopic_results.csv')
keyword_df = pd.read_csv('keyword_frequency.csv')

print(f"Toplam {len(data_df)} tez yüklendi")
print(f"Zaman aralığı: {data_df['year'].min()} - {data_df['year'].max()}")

# ============= 1. TEZ TİPİ DAĞILIMI =============
print("\n1. TEZ TİPİ ANALİZİ")
print("="*60)

thesis_types = data_df['thesis_type'].value_counts()
phd_ratio = (thesis_types.get('Doktora', 0) / len(data_df)) * 100

# Şekil 1: Tez Tipi Pasta Grafiği
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

colors = ['#3498db', '#e74c3c']
explode = (0.05, 0)
ax1.pie(thesis_types.values, labels=thesis_types.index, autopct='%1.1f%%',
        colors=colors, explode=explode, shadow=True, startangle=90)
ax1.set_title('Tez Tipi Dağılımı (1984-2024)', fontsize=14, fontweight='bold')

# Yıllara göre tez tipi dağılımı
yearly_types = data_df.groupby(['year', 'thesis_type']).size().unstack(fill_value=0)
yearly_types.plot(kind='area', stacked=True, ax=ax2, alpha=0.7, color=colors)
ax2.set_xlabel('Yıl')
ax2.set_ylabel('Tez Sayısı')
ax2.set_title('Yıllara Göre Tez Tipi Dağılımı', fontsize=14, fontweight='bold')
ax2.legend(title='Tez Tipi', loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure1_thesis_types.png', dpi=300, bbox_inches='tight')
plt.show()

# ============= 2. TEMPORAL ANALİZ =============
print("\n2. ZAMANSAL ANALİZ")
print("="*60)

# Yıllık tez sayıları
yearly_counts = data_df['year'].value_counts().sort_index()

# Son 10 yıl detaylı analiz
recent_years = data_df[data_df['year'] >= 2015]
recent_counts = recent_years['year'].value_counts().sort_index()

# Şekil 2: Temporal Trend Analizi
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 2.1: Genel trend
axes[0, 0].plot(yearly_counts.index, yearly_counts.values, 'b-', linewidth=2, marker='o', markersize=4)
axes[0, 0].fill_between(yearly_counts.index, yearly_counts.values, alpha=0.3)
axes[0, 0].set_xlabel('Yıl')
axes[0, 0].set_ylabel('Tez Sayısı')
axes[0, 0].set_title('Yıllık Tez Üretimi (1984-2024)', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# 2.2: Son 10 yıl detay
axes[0, 1].bar(recent_counts.index, recent_counts.values, color='steelblue', edgecolor='navy', linewidth=1.5)
axes[0, 1].set_xlabel('Yıl')
axes[0, 1].set_ylabel('Tez Sayısı')
axes[0, 1].set_title('Son 10 Yıl Detaylı Görünüm (2015-2024)', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Yıl üzerine değerleri yaz
for i, v in enumerate(recent_counts.values):
    axes[0, 1].text(recent_counts.index[i], v + 10, str(v), ha='center', fontweight='bold')

# 2.3: Büyüme oranı
growth_rates = yearly_counts.pct_change() * 100
growth_rates = growth_rates.fillna(0)
positive_growth = growth_rates.apply(lambda x: x if x > 0 else 0)
negative_growth = growth_rates.apply(lambda x: x if x < 0 else 0)

axes[1, 0].bar(growth_rates.index, positive_growth.values, color='green', alpha=0.7, label='Pozitif Büyüme')
axes[1, 0].bar(growth_rates.index, negative_growth.values, color='red', alpha=0.7, label='Negatif Büyüme')
axes[1, 0].axhline(y=0, color='black', linewidth=0.5)
axes[1, 0].set_xlabel('Yıl')
axes[1, 0].set_ylabel('Büyüme Oranı (%)')
axes[1, 0].set_title('Yıllık Büyüme Oranları', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 2.4: Kümülatif büyüme
cumulative = yearly_counts.cumsum()
axes[1, 1].plot(cumulative.index, cumulative.values, 'g-', linewidth=3)
axes[1, 1].fill_between(cumulative.index, cumulative.values, alpha=0.3, color='green')
axes[1, 1].set_xlabel('Yıl')
axes[1, 1].set_ylabel('Kümülatif Tez Sayısı')
axes[1, 1].set_title('Kümülatif Tez Büyümesi', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure2_temporal_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============= 3. BERTOPIC ANALİZİ =============
print("\n3. BERTOPIC KONU MODELLEMESİ")
print("="*60)

# Topic dağılımı
topic_distribution = bertopic_results_df['bertopic_topic'].value_counts().sort_index()
top_10_topics = topic_distribution.head(10)

# Topic bilgileri ile birleştirme
topic_names = topic_info_df.set_index('Topic')['Name'].to_dict()

# Şekil 3: BERTopic Sonuçları
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 3.1: Top 10 Topics Bar Chart
bars = axes[0, 0].barh(range(len(top_10_topics)), top_10_topics.values, color='teal')
axes[0, 0].set_yticks(range(len(top_10_topics)))
axes[0, 0].set_yticklabels([f"Topic {i}" for i in top_10_topics.index])
axes[0, 0].set_xlabel('Tez Sayısı')
axes[0, 0].set_title('En Popüler 10 Araştırma Konusu', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, axis='x')

# Değerleri bar üzerine yaz
for i, bar in enumerate(bars):
    width = bar.get_width()
    axes[0, 0].text(width + 20, bar.get_y() + bar.get_height()/2, 
                    f'{int(width)}', ha='left', va='center')

# 3.2: Topic Evolution Heatmap
topic_yearly = bertopic_results_df.groupby(['year', 'bertopic_topic']).size().unstack(fill_value=0)
topic_yearly_top = topic_yearly[top_10_topics.index].T

sns.heatmap(topic_yearly_top.loc[:, 2015:2024], cmap='YlOrRd', annot=True, fmt='d', 
            cbar_kws={'label': 'Tez Sayısı'}, ax=axes[0, 1])
axes[0, 1].set_title('Konu Evrim Isı Haritası (2015-2024)', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Yıl')
axes[0, 1].set_ylabel('Konu No')

# 3.3: Topic Prevalence Over Time
for topic_id in top_10_topics.index[:5]:  # İlk 5 topic
    topic_trend = topic_yearly[topic_id] if topic_id in topic_yearly.columns else pd.Series()
    if not topic_trend.empty:
        axes[1, 0].plot(topic_trend.index, topic_trend.values, 
                       marker='o', label=f'Topic {topic_id}', linewidth=2)

axes[1, 0].set_xlabel('Yıl')
axes[1, 0].set_ylabel('Tez Sayısı')
axes[1, 0].set_title('İlk 5 Konunun Zaman İçindeki Gelişimi', fontsize=12, fontweight='bold')
axes[1, 0].legend(loc='upper left')
axes[1, 0].grid(True, alpha=0.3)

# 3.4: Topic Diversity by Year
diversity_by_year = bertopic_results_df.groupby('year')['bertopic_topic'].nunique()
axes[1, 1].bar(diversity_by_year.index, diversity_by_year.values, 
               color='purple', alpha=0.7, edgecolor='darkpurple', linewidth=1.5)
axes[1, 1].set_xlabel('Yıl')
axes[1, 1].set_ylabel('Benzersiz Konu Sayısı')
axes[1, 1].set_title('Yıllara Göre Konu Çeşitliliği', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figure3_bertopic_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============= 4. ANAHTAR KELİME ANALİZİ =============
print("\n4. ANAHTAR KELİME ANALİZİ")
print("="*60)

# Top 20 keywords
top_20_keywords = keyword_df.head(20)

# Şekil 4: Keyword Analysis
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# 4.1: Top Keywords Bar Chart
axes[0].barh(range(len(top_20_keywords)), top_20_keywords['Frequency'].values, 
             color=plt.cm.viridis(np.linspace(0.3, 0.9, len(top_20_keywords))))
axes[0].set_yticks(range(len(top_20_keywords)))
axes[0].set_yticklabels(top_20_keywords['Keyword'].values, fontsize=9)
axes[0].set_xlabel('Frekans')
axes[0].set_title('En Sık Kullanılan 20 Anahtar Kelime', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')

# 4.2: Word Cloud
if len(keyword_df) > 0:
    word_freq = dict(zip(keyword_df['Keyword'].head(100), keyword_df['Frequency'].head(100)))
    wordcloud = WordCloud(width=800, height=400, background_color='white', 
                          colormap='viridis', relative_scaling=0.5).generate_from_frequencies(word_freq)
    axes[1].imshow(wordcloud, interpolation='bilinear')
    axes[1].axis('off')
    axes[1].set_title('Anahtar Kelime Bulutu', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('figure4_keyword_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============= 5. KARŞILAŞTIRMALI ANALİZ =============
print("\n5. KARŞILAŞTIRMALI ANALİZ")
print("="*60)

# Dönem bazlı analiz
periods = {
    '1984-1990': data_df[(data_df['year'] >= 1984) & (data_df['year'] <= 1990)],
    '1991-2000': data_df[(data_df['year'] >= 1991) & (data_df['year'] <= 2000)],
    '2001-2010': data_df[(data_df['year'] >= 2001) & (data_df['year'] <= 2010)],
    '2011-2020': data_df[(data_df['year'] >= 2011) & (data_df['year'] <= 2020)],
    '2021-2024': data_df[(data_df['year'] >= 2021) & (data_df['year'] <= 2024)]
}

period_stats = []
for period, period_data in periods.items():
    stats = {
        'Dönem': period,
        'Toplam Tez': len(period_data),
        'Yüksek Lisans': len(period_data[period_data['thesis_type'].str.contains('Yüksek|Master', case=False, na=False)]),
        'Doktora': len(period_data[period_data['thesis_type'].str.contains('Doktor|PhD', case=False, na=False)]),
        'Yıllık Ortalama': len(period_data) / (int(period.split('-')[1]) - int(period.split('-')[0]) + 1)
    }
    period_stats.append(stats)

period_df = pd.DataFrame(period_stats)

# Şekil 5: Period Comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 5.1: Period Distribution
x = np.arange(len(period_df))
width = 0.35
axes[0, 0].bar(x - width/2, period_df['Yüksek Lisans'], width, label='Yüksek Lisans', color='skyblue')
axes[0, 0].bar(x + width/2, period_df['Doktora'], width, label='Doktora', color='lightcoral')
axes[0, 0].set_xlabel('Dönem')
axes[0, 0].set_ylabel('Tez Sayısı')
axes[0, 0].set_title('Dönemlere Göre Tez Dağılımı', fontsize=12, fontweight='bold')
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(period_df['Dönem'], rotation=45)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 5.2: Average Production
axes[0, 1].plot(period_df['Dönem'], period_df['Yıllık Ortalama'], 'go-', linewidth=2, markersize=8)
axes[0, 1].set_xlabel('Dönem')
axes[0, 1].set_ylabel('Yıllık Ortalama Tez Sayısı')
axes[0, 1].set_title('Dönemsel Yıllık Ortalama Üretim', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)
for i, v in enumerate(period_df['Yıllık Ortalama']):
    axes[0, 1].text(i, v + 5, f'{v:.1f}', ha='center', fontweight='bold')

# 5.3: PhD Ratio Evolution
phd_ratios = [(row['Doktora'] / row['Toplam Tez'] * 100) if row['Toplam Tez'] > 0 else 0 
              for _, row in period_df.iterrows()]
axes[1, 0].bar(period_df['Dönem'], phd_ratios, color='orange', alpha=0.7, edgecolor='darkorange', linewidth=2)
axes[1, 0].set_xlabel('Dönem')
axes[1, 0].set_ylabel('Doktora Oranı (%)')
axes[1, 0].set_title('Doktora Tez Oranının Evrimi', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='y')
axes[1, 0].set_xticklabels(period_df['Dönem'], rotation=45)

# 5.4: Growth Acceleration
growth_acceleration = [0]  # İlk dönem için 0
for i in range(1, len(period_df)):
    prev_avg = period_df.iloc[i-1]['Yıllık Ortalama']
    curr_avg = period_df.iloc[i]['Yıllık Ortalama']
    acceleration = ((curr_avg - prev_avg) / prev_avg * 100) if prev_avg > 0 else 0
    growth_acceleration.append(acceleration)

axes[1, 1].plot(period_df['Dönem'], growth_acceleration, 'rs-', linewidth=2, markersize=8)
axes[1, 1].axhline(y=0, color='black', linewidth=0.5)
axes[1, 1].set_xlabel('Dönem')
axes[1, 1].set_ylabel('Büyüme Hızlanması (%)')
axes[1, 1].set_title('Dönemsel Büyüme Hızlanması', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_xticklabels(period_df['Dönem'], rotation=45)

plt.tight_layout()
plt.savefig('figure5_comparative_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============= 6. İSTATİSTİKSEL ÖZET TABLOSU =============
print("\n6. İSTATİSTİKSEL ÖZET")
print("="*60)

# Özet istatistikler
summary_stats = {
    'Metrik': [
        'Toplam Tez Sayısı',
        'Yüksek Lisans Tezi',
        'Doktora Tezi',
        'Doktora Oranı (%)',
        'Analiz Edilen Yıl Aralığı',
        'En Üretken Yıl',
        'En Üretken Yıldaki Tez Sayısı',
        'Son 5 Yıl Toplam Tez',
        'Son 5 Yıl Ortalama',
        'Benzersiz Konu Sayısı',
        'En Popüler Konu ID',
        'Ortalama Yıllık Büyüme (%)',
        'Anahtar Kelime Sayısı'
    ],
    'Değer': [
        len(data_df),
        len(data_df[data_df['thesis_type'].str.contains('Yüksek|Master', case=False, na=False)]),
        len(data_df[data_df['thesis_type'].str.contains('Doktor|PhD', case=False, na=False)]),
        f"{phd_ratio:.2f}",
        f"{data_df['year'].min()}-{data_df['year'].max()}",
        yearly_counts.idxmax(),
        yearly_counts.max(),
        len(data_df[data_df['year'] >= 2020]),
        f"{len(data_df[data_df['year'] >= 2020]) / 5:.1f}",
        bertopic_results_df['bertopic_topic'].nunique(),
        topic_distribution.idxmax() if not topic_distribution.empty else 'N/A',
        f"{growth_rates.mean():.2f}",
        len(keyword_df)
    ]
}

summary_df = pd.DataFrame(summary_stats)
print(summary_df.to_string(index=False))
summary_df.to_csv('summary_statistics.csv', index=False, encoding='utf-8-sig')
print("\n✓ Özet istatistikler 'summary_statistics.csv' dosyasına kaydedildi")

# ============= 7. LATEX TABLO ÇIKTILARI =============
print("\n7. LATEX TABLOLARI OLUŞTURULUYOR")
print("="*60)

# LaTeX tablo fonksiyonu
def to_latex_table(df, caption, label):
    latex = "\\begin{table}[ht]\n\\centering\n"
    latex += f"\\caption{{{caption}}}\n"
    latex += f"\\label{{tab:{label}}}\n"
    latex += "\\begin{tabular}{" + "l" * len(df.columns) + "}\n\\hline\n"
    latex += " & ".join(df.columns) + " \\\\ \\hline\n"
    for _, row in df.iterrows():
        latex += " & ".join(str(v) for v in row.values) + " \\\\\n"
    latex += "\\hline\n\\end{tabular}\n\\end{table}\n"
    return latex

# LaTeX tabloları oluştur
latex_tables = []

# Tablo 1: Dönemsel Dağılım
latex_tables.append(to_latex_table(period_df, 
                                   "Dönemlere Göre Tez Dağılımı", 
                                   "period_distribution"))

# Tablo 2: Top 10 Topics
top_topics_df = pd.DataFrame({
    'Konu No': [f"Topic {i}" for i in top_10_topics.index],
    'Tez Sayısı': top_10_topics.values,
    'Oran (%)': [f"{v/len(bertopic_results_df)*100:.2f}" for v in top_10_topics.values]
})
latex_tables.append(to_latex_table(top_topics_df.head(10), 
                                   "En Popüler 10 Araştırma Konusu", 
                                   "top_topics"))

# Tablo 3: Yıllık İstatistikler (Son 10 yıl)
recent_stats_df = pd.DataFrame({
    'Yıl': recent_counts.index,
    'Tez Sayısı': recent_counts.values,
    'Büyüme (%)': [f"{v:.1f}" for v in growth_rates[recent_counts.index].fillna(0)]
})
latex_tables.append(to_latex_table(recent_stats_df, 
                                   "Son 10 Yıl Tez İstatistikleri", 
                                   "recent_stats"))

# LaTeX tablolarını dosyaya kaydet
with open('latex_tables.tex', 'w', encoding='utf-8') as f:
    for table in latex_tables:
        f.write(table)
        f.write("\n\n")

print("✓ LaTeX tabloları 'latex_tables.tex' dosyasına kaydedildi")

# ============= 8. SONUÇ RAPORU =============
print("\n" + "="*60)
print("ANALİZ TAMAMLANDI!")
print("="*60)
print("\nOluşturulan dosyalar:")
print("1. figure1_thesis_types.png - Tez tipi dağılımı")
print("2. figure2_temporal_analysis.png - Zamansal analiz")
print("3. figure3_bertopic_analysis.png - BERTopic konu modelleme")
print("4. figure4_keyword_analysis.png - Anahtar kelime analizi")
print("5. figure5_comparative_analysis.png - Karşılaştırmalı analiz")
print("6. summary_statistics.csv - Özet istatistikler")
print("7. latex_tables.tex - LaTeX tablo kodları")

print("\n" + "="*60)
print("ÖNEMLİ BULGULAR:")
print("="*60)
print(f"• Toplam {len(data_df)} tez analiz edildi")
print(f"• Doktora tezi oranı: %{phd_ratio:.2f}")
print(f"• En üretken yıl: {yearly_counts.idxmax()} ({yearly_counts.max()} tez)")
print(f"• Son 5 yılda {len(data_df[data_df['year'] >= 2020])} tez üretildi")
print(f"• {bertopic_results_df['bertopic_topic'].nunique()} farklı araştırma konusu tespit edildi")
print(f"• Ortalama yıllık büyüme: %{growth_rates.mean():.2f}")

# Period karşılaştırması
print("\n" + "-"*40)
print("DÖNEMSEL KARŞILAŞTIRMA:")
print("-"*40)
for _, row in period_df.iterrows():
    print(f"{row['Dönem']}: {row['Toplam Tez']} tez (Yıllık ort: {row['Yıllık Ortalama']:.1f})")

print("\n✓ Tüm analizler başarıyla tamamlandı!")
print("✓ Grafikleri ve tabloları tezinizde kullanabilirsiniz.")
