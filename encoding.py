import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#  When working with machine learning models, we often encounter categorical data—data that consists of labels or
# categories instead of numerical values. However, machine learning models work best with numbers, so we need to
# convert categorical data into numerical form using data encoding techniques.


# kategorik metinleri numarik metinlere çevirip veri analizi yapmaya yaranayan yollar encoding yollarıdır


from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

df = sns.load_dataset("titanic")
df[["sex", "class", "embark_town"]].isna().sum()
print(df[["sex", "class", "embark_town"]].isna().sum())
df = df.dropna(subset=['embark_town'])
print(df)

# boş veri olup olmadığını konrtol ediyoruz
df[["sex", "class", "embark_town"]].isna().sum()


# burada ise istediğimiz kategorik değerlerin sayısını buluyoruz
df["sex"].value_counts()
df['embark_town'].value_counts()
df['class'].value_counts()

#label encoder
df_label =df.copy()
label_encoder = LabelEncoder()

df_label["sex"]=label_encoder.fit_transform(df_label["sex"])

print(df_label)

#ordinal encoder

df_ordinal=df.copy()
class_order =["Third","Second","First"]
ordinal_encoder = OrdinalEncoder(categories=[class_order])
df_ordinal["class"]=ordinal_encoder.fit_transform(df_ordinal[["class"]])
print(df_ordinal)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
df["sex"].value_counts().plot(kind="bar", ax=axes[0], title="Original Categorical")











