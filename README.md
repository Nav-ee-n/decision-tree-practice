
# Decision Tree

## 1. What is a Decision Tree?

A Decision Tree is a supervised Machine Learning algorithm used for both classification and regression.

It makes predictions by learning a series of decisions based on input features.

It resembles a flowchart where each internal node represents a condition, each branch represents an outcome, and each leaf node represents a final prediction.

Examples:
- Predicting whether a customer will purchase a product.
- Detecting fraudulent transactions.
- Predicting whether a patient has a particular disease.
- Predicting house prices.

## 2. Structure of a Decision Tree

A Decision Tree consists of three main components:

| Component | Description |
|---|---|
| Root Node | The starting point of the tree, containing the entire dataset |
| Decision Node | A node that splits data based on a feature condition |
| Leaf Node | The final node that provides the prediction |
| Branch | Connects nodes and represents the outcome of a decision |

## 3. How Decision Trees Work

1. Start with the complete training dataset.
2. Identify the best feature for splitting the data.
3. Divide the dataset into smaller subsets based on that feature.
4. Repeat the splitting process for each subset.
5. Continue until a stopping condition is reached.
6. Use the final leaf node to make predictions.

The algorithm selects splits that improve the purity of the resulting groups.

## 4. Splitting Criteria

Decision Trees use different mathematical criteria to determine the best feature for splitting.

### Gini Impurity

Measures how frequently a randomly selected sample would be incorrectly classified if it were labeled according to the class distribution in a node.

Gini = 1 - Σ(pi²)

Where:
- pi = Proportion of samples belonging to class i.
- Lower Gini impurity indicates a purer node.
- Gini = 0 means the node contains only one class.

### Entropy

Measures the uncertainty or disorder in a dataset.

Entropy = -Σ(pi × log2(pi))

Where:
- pi = Probability of class i.
- Lower entropy indicates greater purity.
- Entropy = 0 means the node contains only one class.

### Information Gain

Measures the reduction in entropy after splitting a dataset.

Information Gain = Parent Entropy - Weighted Child Entropy

A split with higher information gain is preferred.

### Gini vs Entropy

| Gini Impurity | Entropy |
|---|---|
| Measures impurity | Measures uncertainty |
| Generally faster to calculate | Involves logarithmic calculations |
| Commonly used in CART | Used in algorithms such as ID3 |
| Lower value is better | Lower value is better |

## 5. Types of Decision Trees

### Classification Tree

Used when the target variable contains categorical classes.

Example: Predicting whether an email is Spam or Not Spam.

### Regression Tree

Used when the target variable contains continuous numerical values.

Example: Predicting house prices based on property features.

Regression trees commonly use criteria such as squared error to select splits.

## 6. Overfitting and Pruning

Decision Trees can easily overfit when they grow too deep.

An overly complex tree may memorize the training data instead of learning general patterns.

### Pre-Pruning

Stops the tree from growing too much during training.

Common parameters:
- max_depth
- min_samples_split
- min_samples_leaf
- max_leaf_nodes

### Post-Pruning

Allows the tree to grow first and then removes unnecessary branches.

Cost-complexity pruning is one common post-pruning technique.

The ccp_alpha parameter controls the strength of pruning.

Higher ccp_alpha generally produces a smaller tree.

## 7. Important Hyperparameters

| Parameter | Description |
|---|---|
| criterion | Function used to measure split quality |
| max_depth | Maximum depth of the tree |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required in a leaf |
| max_features | Number of features considered when searching for a split |
| max_leaf_nodes | Maximum number of leaf nodes |
| ccp_alpha | Complexity parameter for pruning |
| random_state | Controls randomness for reproducibility |

## 8. Advantages and Disadvantages

### Advantages

- Easy to understand and visualize.
- Handles numerical and categorical concepts after suitable preprocessing.
- Requires little feature scaling.
- Can model non-linear relationships.
- Supports both classification and regression.

### Disadvantages

- Can easily overfit training data.
- Small changes in data can produce a different tree.
- Greedy splitting does not guarantee a globally optimal tree.
- Deep trees can become difficult to interpret.
- Can be biased toward features with many possible split points in some settings.

## 9. Python Implementation

### Decision Tree Classification using the Iris Dataset

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create the model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

## 10. Visualizing a Decision Tree

Scikit-learn provides plot_tree() to visualize the trained tree.

```python
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(15, 8))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)

plt.show()
```

## 11. Decision Tree Regression

DecisionTreeRegressor is used to predict continuous numerical values.

```python
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)
```

For an actual regression task, use a dataset with a continuous target variable.

## 12. Key Takeaways

- Decision Trees are supervised learning algorithms.
- They support classification and regression.
- Gini Impurity and Entropy are common classification splitting criteria.
- Information Gain measures the improvement in split quality.
- Deep trees can cause overfitting.
- Pre-pruning and post-pruning help control tree complexity.
- Feature scaling is generally not required.
- Decision Trees form the foundation of ensemble algorithms such as Random Forest and Gradient Boosting.

---

**Next:** Experiment with different tree depths, Gini vs Entropy, and pruning techniques to understand their effect on model performance.
