import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('data/data.csv')

# Show first 5 rows
print('=== First 5 Rows ===')
print(df.head())
# Show column info
print('\n=== Dataset Info ===')
print(df.info())
# Show basic statistics
print('\n=== Summary Statistics ===')
print(df.describe())


# Check for missing values
print('Missing values in each column:')
print(df.isnull().sum())

# Remove any duplicate rows
df = df.drop_duplicates()
print('\nCleaning done!')
print('Total rows after cleaning:', len(df))
print('Missing values after cleaning:')
print(df.isnull().sum())


plt.figure(figsize=(8, 5))
plt.scatter(df['study_hours'], df['final_score'],
color='purple', s=80, alpha=0.7)
plt.xlabel('Study Hours Per Day')
plt.ylabel('Final Score')
plt.title('Study Hours vs Final Score')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/chart1_study_hours.png') # saves image to your folder
#plt.show()

gender_avg = df.groupby('gender')['final_score'].mean()
plt.figure(figsize=(6, 4))
gender_avg.plot(kind='bar', color=['#1E88E5', "#761F04"], edgecolor='white')
plt.xlabel('Gender')
plt.ylabel('Average Final Score')
plt.title('Average Score by Gender')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('output/chart2_gender.png')
#plt.show()


num_cols = ['study_hours','attendance','previous_score','final_score']
plt.figure(figsize=(8, 5))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='Blues', fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('output/chart3_heatmap.png')
#plt.show()



# X = input features, y = what we want to predict
X = df[['study_hours', 'attendance', 'previous_score']]
y = df['final_score']

# Split into 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)


# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Test the model
y_pred = model.predict(X_test)


print('R2 Score :', round(r2_score(y_test, y_pred), 3))
print('MSE :', round(mean_squared_error(y_test, y_pred), 3))
# Predict score for a brand new student


new_student = pd.DataFrame({
'study_hours' : [100],
'attendance' : [10],
'previous_score' : [10]
})
predicted = model.predict(new_student)
print('\nPredicted final score:', round(predicted[0], 2))
