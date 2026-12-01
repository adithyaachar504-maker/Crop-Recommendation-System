#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seabron as sns
import os 
sns.set_style("whitegrid")


# In[ ]:


df=pd.read_csv("D:\\ML_Project_Demo\\Crop_Prediction\\Crop_recommendation.csv")
df.head()


# In[18]:


df.shape


# In[3]:


df.info()


# In[5]:


df.isnull().sum()


# In[6]:


df.count()


# In[50]:


df.describe()


# In[8]:


import seaborn as sns
import numpy as np


# In[31]:


sns.heatmap(df.drop(columns=["label"]).corr(),
            annot=True, cmap="coolwarm", fmt=".2f")


# In[27]:


sns.histplot(df['N'])
plt.title("Histogram of the N v/s Value")
plt.xlabel("N")
plt.ylabel("Reading")
plt.show()


# In[32]:


sns.histplot(df['K'])
plt.title("Histogram of the k v/s Value")
plt.xlabel("k")
plt.ylabel("Reading")
plt.show()


# In[34]:


unique_val=df['labbel'].unique()b
unique_val


# In[55]:


nutirents=["N","P","K"]
crop_analysis=df.groupby("label")[nutirents].agg(
["min","max","mean"])
print(crop_analysis)


# In[53]:


sns.boxplot(
data=df,
x=df['N'],
y=df['label'],
palette="Set2")

plt.xlabel("Nitrogen Value (N)")
plt.ylabel("Crop Name")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# In[64]:


sns.boxplot(
data=df,
x=df['P'],
y=df['label'],
palette="husl")

plt.xlabel("Phospheres Value (P)")
plt.ylabel("Crop Name")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# In[63]:


sns.boxplot(
data=df,
x=df['K'],
y=df['label'],
palette="husl")

plt.xlabel("Potassium Value (K)")
plt.ylabel("Crop Name")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# In[62]:


sns.histplot(x=df['label'])
plt.title("Histogram of Label v/s Counts")
plt.xlabel("Crops")
plt.ylabel("Counts")
plt.xticks(rotation=90)
plt.show()


# In[ ]:




