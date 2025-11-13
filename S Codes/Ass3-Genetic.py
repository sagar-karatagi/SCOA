import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

csv_path = "SCOA_A4.csv"

data = pd.read_csv(csv_path)

X = data[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values
y = data['species'].values

le = LabelEncoder()
y = le.fit_transform(y)

def fitness_function(params):
    C, gamma = params
    model = SVC(C=C, gamma=gamma)
    scores = cross_val_score(model, X, y, cv=3)
    return scores.mean()

def tournament_selection(population, fitness_scores):
    i1, i2 = random.sample(range(len(population)), 2)
    return population[i1] if fitness_scores[i1] > fitness_scores[i2] else population[i2]

def crossover(parent1, parent2):
    if random.random() < 0.5:
        return [parent1[0], parent2[1]]
    else:
        return [parent2[0], parent1[1]]

# ==== MUTATION ====
def mutation(offspring, rate=0.5):
    if random.random() < rate:
        offspring[0] *= np.random.uniform(0.5, 1.5)
    if random.random() < rate:
        offspring[1] *= np.random.uniform(0.5, 1.5)
    return np.clip(offspring, 0.0001, 10)

# ==== GENETIC ALGORITHM ====
def genetic_algorithm(generations=20, population_size=10):
    population = np.random.uniform(0.001,10, (population_size, 2))
    best_accuracy_per_gen = []

    for gen in range(generations):
        fitness_scores = [fitness_function(ind) for ind in population]
        new_population = []

        for _ in range(population_size):
            parent1 = tournament_selection(population, fitness_scores)
            parent2 = tournament_selection(population, fitness_scores)
            offspring = crossover(parent1, parent2)
            offspring = mutation(offspring)
            new_population.append(offspring)

        population = np.array(new_population)
        best_fitness = max(fitness_scores)
        best_accuracy_per_gen.append(best_fitness)
        print(f"Generation {gen+1} - Best Accuracy: {best_fitness:.4f}")

    return best_accuracy_per_gen

# ==== SIMPLE GRID SEARCH ====
def simple_grid_search(C_values, gamma_values):
    best_accuracy = 0
    accuracies = []
    steps = 0

    for C in C_values:
        for gamma in gamma_values:
            acc = fitness_function([C, gamma])
            steps += 1
            best_accuracy = max(best_accuracy, acc)
            accuracies.append(best_accuracy)

    print(f"\nGrid Search - Total Steps: {steps}, Best Accuracy: {best_accuracy:.4f}")
    return accuracies

# ==== RUN OPTIMIZATION ====
best_scores_ga = genetic_algorithm(generations=25, population_size=10)

C_values = np.linspace(0.001, 10, 5)
gamma_values = np.linspace(0.001, 1, 5)
best_scores_grid = simple_grid_search(C_values, gamma_values)

# ==== PLOT RESULTS ====
plt.figure(figsize=(8,5))
plt.plot(best_scores_ga, marker='o', label='Genetic Algorithm', color='blue')
plt.plot(best_scores_grid, marker='x', label='Grid Search', color='red', linestyle='--')
plt.title("GA vs Grid Search Optimization Progress")
plt.xlabel("Steps / Generations")
plt.ylabel("Best Accuracy")
plt.legend()
plt.grid(True)
plt.show()
