df = pd.read_csv("titanic_dataset.csv")
print(df)

   PassengerId  Survived  Pclass  \
0            1         0       3   
1            2         1       1   
2            3         1       3   
3            4         1       1   
4            5         0       3   
5            6         0       3   
6            7         0       1   
7            8         1       3   
8            9         1       3   
9           10         1       2   

                                                Name     Sex   Age  SibSp  \
0                            Braund, Mr. Owen Harris    male  22.0      1   
1  Cumings, Mrs. John Bradley (Florence Briggs Th...  female  38.0      1   
2                             Heikkinen, Miss. Laina  female  26.0      0   
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)  female  35.0      1   
4                           Allen, Mr. William Henry    male  35.0      0   
5                                   Moran, Mr. James    male   NaN      0   
6                            McCarthy, Mr. Timothy J    male  54.0      0   
7                     Palsson, Master. Gosta Leonard    male   2.0      3   
8  Johnson, Mrs. Oscar W (Elisabeth Vilhelmina Berg)  female  27.0      0   
9                Nasser, Mrs. Nicholas (Adele Achem)  female  14.0      1   

   Parch            Ticket     Fare Cabin Embarked  
0      0         A/5 21171   7.2500   NaN        S  
1      0          PC 17599  71.2833   C85        C  
2      0  STON/O2. 3101282   7.9250   NaN        S  
3      0            113803  53.1000  C123        S  
4      0            373450   8.0500   NaN        S  
5      0            330877   8.4583   NaN        Q  
6      0             17463  51.8625   E46        S  
7      1            349909  21.0750   NaN        S  
8      2            347742  11.1333   NaN        S  
9      0            237736  30.0708   NaN        C  



df.info()

<class 'pandas.core.frame.DataFrame'>
RangeIndex: 10 entries, 0 to 9
Data columns (total 12 columns):
 #   Column       Non-Null Count  Dtype  
---  ------       --------------  -----  
 0   PassengerId  10 non-null     int64  
 1   Survived     10 non-null     int64  
 2   Pclass       10 non-null     int64  
 3   Name         10 non-null     object 
 4   Sex          10 non-null     object 
 5   Age          9 non-null      float64
 6   SibSp        10 non-null     int64  
 7   Parch        10 non-null     int64  
 8   Ticket       10 non-null     object 
 9   Fare         10 non-null     float64
 10  Cabin        3 non-null      object 
 11  Embarked     10 non-null     object 
dtypes: float64(2), int64(5), object(5)
memory usage: 1.1+ KB

df.isnull().sum()


0
PassengerId	0
Survived	0
Pclass	0
Name	0
Sex	0
Age	1
SibSp	0
Parch	0
Ticket	0
Fare	0
Cabin	7
Embarked	0

dtype: int64

df.describe()


PassengerId	Survived	Pclass	Age	SibSp	Parch	Fare
count	10.00000	10.000000	10.000000	9.000000	10.000000	10.000000	10.000000
mean	5.50000	0.600000	2.300000	28.111111	0.700000	0.300000	27.020820
std	3.02765	0.516398	0.948683	14.945271	0.948683	0.674949	23.601938
min	1.00000	0.000000	1.000000	2.000000	0.000000	0.000000	7.250000
25%	3.25000	0.000000	1.250000	22.000000	0.000000	0.000000	8.152075
50%	5.50000	1.000000	3.000000	27.000000	0.500000	0.000000	16.104150
75%	7.75000	1.000000	3.000000	35.000000	1.000000	0.000000	46.414575
max	10.00000	1.000000	3.000000	54.000000	3.000000	2.000000	71.283300

result = df['Pclass'].unique()
print(result)

[3 1 2]

result = df['Embarked'].unique()
print(result)

['S' 'C' 'Q']

median_age = df['Age'].median()
df['Age'].fillna(median_age, inplace=True)
df.isnull().sum()


0
PassengerId	0
Survived	0
Pclass	0
Name	0
Sex	0
Age	0
SibSp	0
Parch	0
Ticket	0
Fare	0
Cabin	7
Embarked	0

dtype: int64

mode_emb = df['Embarked'].mode()[0]
df['Embarked'] = df['Embarked'].fillna(mode_emb)

df = df.drop('Cabin', axis=1)

df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})


PassengerId	Survived	Pclass	Name	Sex	Age	SibSp	Parch	Ticket	Fare	Embarked
0	1	0	3	Braund, Mr. Owen Harris	1	22.0	1	0	A/5 21171	7.2500	S
1	2	1	1	Cumings, Mrs. John Bradley (Florence Briggs Th...	0	38.0	1	0	PC 17599	71.2833	C

pd.get_dummies(df)


PassengerId	Survived	Pclass	Sex	Age	SibSp	Parch	Fare	Name_Allen, Mr. William Henry	Name_Braund, Mr. Owen Harris	...	Ticket_330877	Ticket_347742	Ticket_349909	Ticket_373450	Ticket_A/5 21171	Ticket_PC 17599	Ticket_STON/O2. 3101282	Embarked_C	Embarked_Q	Embarked_S
0	1	0	3	1	22.0	1	0	7.2500	False	True	...	False	False	False	False	True	False	False	False	False	True
1	2	1	1	0	38.0	1	0	71.2833	False	False	...	False	False	False	False	False	True	False	True	False	False
2	3	1	3	0	26.0	0	0	7.9250	False	False	...	False	False	False	False	False	False	True	False	False	True
3	4	1	1	0	35.0	1	0	53.1000	False	False	...	False	False	False	False	False	False	False	False	False	True
4	5	0	3	1	35.0	0	0	8.0500	True	False	...	False	False	False	True	False	False	False	False	False	True
5	6	0	3	1	27.0	0	0	8.4583	False	False	...	True	False	False	False	False	False	False	False	True	False
6	7	0	1	1	54.0	0	0	51.8625	False	False	...	False	False	False	False	False	False	False	False	False	True
7	8	1	3	1	2.0	3	1	21.0750	False	False	...	False	False	True	False	False	False	False	False	False	True
8	9	1	3	0	27.0	0	2	11.1333	False	False	...	False	True	False	False	False	False	False	False	False	True
9	10	1	2	0	14.0	1	0	30.0708	False	False	...	False	False	False	False	False	False	False	True	False	False
10 rows × 31 columns

columns_to_scale = ['Age', 'Fare']

df_to_scale = df[columns_to_scale]

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(df_to_scale)

scaled_data = scaler.transform(df_to_scale)

    df_scaled_cols = pd.DataFrame(scaled_data, columns=columns_to_scale, index=df.index)

df_scaled_cols.head(5)


Age	Fare
0	-0.448712	-0.882990
1	0.747853	1.976819
2	-0.149571	-0.852844
3	0.523497	1.164729
4	0.523497	-0.847261

df_final = df.drop(columns=columns_to_scale)

df_final = pd.concat([df_final, df_scaled_cols], axis=1)

df_final.head(5)


PassengerId	Survived	Pclass	Name	Sex	SibSp	Parch	Ticket	Embarked	Age	Fare
0	1	0	3	Braund, Mr. Owen Harris	1	1	0	A/5 21171	S	-0.448712	-0.882990
1	2	1	1	Cumings, Mrs. John Bradley (Florence Briggs Th...	0	1	0	PC 17599	C	0.747853	1.976819
2	3	1	3	Heikkinen, Miss. Laina	0	0	0	STON/O2. 3101282	S	-0.149571	-0.852844
3	4	1	1	Futrelle, Mrs. Jacques Heath (Lily May Peel)	0	1	0	113803	S	0.523497	1.164729
4	5	0	3	Allen, Mr. William Henry	1	0	0	373450	S	0.523497	-0.847261


df['Family_Size'] = df['SibSp'] + df['Parch'] + 1


df['IsAlone'] = (df['Family_Size'] == 1).astype(int)

df.head(5)


PassengerId	Survived	Pclass	Name	Sex	Age	SibSp	Parch	Ticket	Fare	Embarked	Family_Size	IsAlone
0	1	0	3	Braund, Mr. Owen Harris	1	22.0	1	0	A/5 21171	7.2500	S	2	0
1	2	1	1	Cumings, Mrs. John Bradley (Florence Briggs Th...	0	38.0	1	0	PC 17599	71.2833	C	2	0
2	3	1	3	Heikkinen, Miss. Laina	0	26.0	0	0	STON/O2. 3101282	7.9250	S	1	1
3	4	1	1	Futrelle, Mrs. Jacques Heath (Lily May Peel)	0	35.0	1	0	113803	53.1000	S	2	0
4	5	0	3	Allen, Mr. William Henry	1	35.0	0	0	373450	8.0500	S	1	1
