```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seabron as sns
import os 
sns.set_style("whitegrid")

```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>N</th>
      <th>P</th>
      <th>K</th>
      <th>temperature</th>
      <th>humidity</th>
      <th>ph</th>
      <th>rainfall</th>
      <th>label</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>90</td>
      <td>42</td>
      <td>43</td>
      <td>20.879744</td>
      <td>82.002744</td>
      <td>6.502985</td>
      <td>202.935536</td>
      <td>rice</td>
    </tr>
    <tr>
      <th>1</th>
      <td>85</td>
      <td>58</td>
      <td>41</td>
      <td>21.770462</td>
      <td>80.319644</td>
      <td>7.038096</td>
      <td>226.655537</td>
      <td>rice</td>
    </tr>
    <tr>
      <th>2</th>
      <td>60</td>
      <td>55</td>
      <td>44</td>
      <td>23.004459</td>
      <td>82.320763</td>
      <td>7.840207</td>
      <td>263.964248</td>
      <td>rice</td>
    </tr>
    <tr>
      <th>3</th>
      <td>74</td>
      <td>35</td>
      <td>40</td>
      <td>26.491096</td>
      <td>80.158363</td>
      <td>6.980401</td>
      <td>242.864034</td>
      <td>rice</td>
    </tr>
    <tr>
      <th>4</th>
      <td>78</td>
      <td>42</td>
      <td>42</td>
      <td>20.130175</td>
      <td>81.604873</td>
      <td>7.628473</td>
      <td>262.717340</td>
      <td>rice</td>
    </tr>
  </tbody>
</table>
</div>




```python
df=pd.read_csv("D:\\ML_Project_Demo\\Crop_Prediction\\Crop_recommendation.csv")
df.head()
```


```python
df.shape
```




    (2200, 8)




```python
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2200 entries, 0 to 2199
    Data columns (total 8 columns):
     #   Column       Non-Null Count  Dtype  
    ---  ------       --------------  -----  
     0   N            2200 non-null   int64  
     1   P            2200 non-null   int64  
     2   K            2200 non-null   int64  
     3   temperature  2200 non-null   float64
     4   humidity     2200 non-null   float64
     5   ph           2200 non-null   float64
     6   rainfall     2200 non-null   float64
     7   label        2200 non-null   object 
    dtypes: float64(4), int64(3), object(1)
    memory usage: 137.6+ KB
    


```python
df.isnull().sum()
```




    N              0
    P              0
    K              0
    temperature    0
    humidity       0
    ph             0
    rainfall       0
    label          0
    dtype: int64




```python
df.count()
```




    N              2200
    P              2200
    K              2200
    temperature    2200
    humidity       2200
    ph             2200
    rainfall       2200
    label          2200
    dtype: int64




```python
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>N</th>
      <th>P</th>
      <th>K</th>
      <th>temperature</th>
      <th>humidity</th>
      <th>ph</th>
      <th>rainfall</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>2200.000000</td>
      <td>2200.000000</td>
      <td>2200.000000</td>
      <td>2200.000000</td>
      <td>2200.000000</td>
      <td>2200.000000</td>
      <td>2200.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>50.551818</td>
      <td>53.362727</td>
      <td>48.149091</td>
      <td>25.616244</td>
      <td>71.481779</td>
      <td>6.469480</td>
      <td>103.463655</td>
    </tr>
    <tr>
      <th>std</th>
      <td>36.917334</td>
      <td>32.985883</td>
      <td>50.647931</td>
      <td>5.063749</td>
      <td>22.263812</td>
      <td>0.773938</td>
      <td>54.958389</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.000000</td>
      <td>5.000000</td>
      <td>5.000000</td>
      <td>8.825675</td>
      <td>14.258040</td>
      <td>3.504752</td>
      <td>20.211267</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>21.000000</td>
      <td>28.000000</td>
      <td>20.000000</td>
      <td>22.769375</td>
      <td>60.261953</td>
      <td>5.971693</td>
      <td>64.551686</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>37.000000</td>
      <td>51.000000</td>
      <td>32.000000</td>
      <td>25.598693</td>
      <td>80.473146</td>
      <td>6.425045</td>
      <td>94.867624</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>84.250000</td>
      <td>68.000000</td>
      <td>49.000000</td>
      <td>28.561654</td>
      <td>89.948771</td>
      <td>6.923643</td>
      <td>124.267508</td>
    </tr>
    <tr>
      <th>max</th>
      <td>140.000000</td>
      <td>145.000000</td>
      <td>205.000000</td>
      <td>43.675493</td>
      <td>99.981876</td>
      <td>9.935091</td>
      <td>298.560117</td>
    </tr>
  </tbody>
</table>
</div>




```python
import seaborn as sns
import numpy as np
```


```python
sns.heatmap(df.drop(columns=["label"]).corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
```




    <Axes: >




    
![png](output_8_1.png)
    



```python
sns.histplot(df['N'])
plt.title("Histogram of the N v/s Value")
plt.xlabel("N")
plt.ylabel("Reading")
plt.show()
```


    
![png](output_9_0.png)
    



```python
sns.histplot(df['K'])
plt.title("Histogram of the k v/s Value")
plt.xlabel("k")
plt.ylabel("Reading")
plt.show()
```


    
![png](output_10_0.png)
    



```python
unique_val=df['labbel'].unique()b
unique_val
```




    array(['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas',
           'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate',
           'banana', 'mango', 'grapes', 'watermelon', 'muskmelon', 'apple',
           'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee'],
          dtype=object)




```python
nutirents=["N","P","K"]
crop_analysis=df.groupby("label")[nutirents].agg(
["min","max","mean"])
print(crop_analysis)
```

                   N                 P                 K             
                 min  max    mean  min  max    mean  min  max    mean
    label                                                            
    apple          0   40   20.80  120  145  134.22  195  205  199.89
    banana        80  120  100.23   70   95   82.01   45   55   50.05
    blackgram     20   60   40.02   55   80   67.47   15   25   19.24
    chickpea      20   60   40.09   55   80   67.79   75   85   79.92
    coconut        0   40   21.98    5   30   16.93   25   35   30.59
    coffee        80  120  101.20   15   40   28.74   25   35   29.94
    cotton       100  140  117.77   35   60   46.24   15   25   19.56
    grapes         0   40   23.18  120  145  132.53  195  205  200.11
    jute          60  100   78.40   35   60   46.86   35   45   39.99
    kidneybeans    0   40   20.75   55   80   67.54   15   25   20.05
    lentil         0   40   18.77   55   80   68.36   15   25   19.41
    maize         60  100   77.76   35   60   48.44   15   25   19.79
    mango          0   40   20.07   15   40   27.18   25   35   29.92
    mothbeans      0   40   21.44   35   60   48.01   15   25   20.23
    mungbean       0   40   20.99   35   60   47.28   15   25   19.87
    muskmelon     80  120  100.32    5   30   17.72   45   55   50.08
    orange         0   40   19.58    5   30   16.55    5   15   10.01
    papaya        31   70   49.88   46   70   59.05   45   55   50.04
    pigeonpeas     0   40   20.73   55   80   67.73   15   25   20.29
    pomegranate    0   40   18.87    5   30   18.75   35   45   40.21
    rice          60   99   79.89   35   60   47.58   35   45   39.87
    watermelon    80  120   99.42    5   30   17.00   45   55   50.22
    


```python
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

```


    
![png](output_13_0.png)
    



```python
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

```


    
![png](output_14_0.png)
    



```python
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
```


    
![png](output_15_0.png)
    



```python
sns.histplot(x=df['label'])
plt.title("Histogram of Label v/s Counts")
plt.xlabel("Crops")
plt.ylabel("Counts")
plt.xticks(rotation=90)
plt.show()
```


    
![png](output_16_0.png)
    



```python

```
