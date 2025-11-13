import numpy as np

# Union Intersection and Complement
X = [1,2,3,4,5]
A = {1:0.2,2:0.8,3:0.6,4:0.3,5:0.7}
B = {1:0.5,2:0.6,3:0.1,4:0.2,5:0.9}

def union(X,A,B):
    temp ={}
    for i in X:
        temp[i] = max(A[i],B[i])
    return temp
def intersection(X,A,B):
    temp ={}
    for i in X:
        temp[i] = min(A[i],B[i])
    return temp
def complement(A):
    temp ={}
    for i in X:
        temp[i] = 1-A[i]
    return temp
print("Union of A and B : "+ str(union(X,A,B)))
print("Intersection of A and B : "+ str(intersection(X,A,B)))
print("Complement of A : "+ str(complement(A)))

# Cartesian Product
def fuzzy_cartesian_product(A, B):
    A_matrix = np.array(list(A.values()))
    B_matrix = np.array(list(B.values()))
    AXB = np.zeros((A_matrix.shape[0], B_matrix.shape[0]))
    for i, a_val in enumerate(A_matrix):
        for j, b_val in enumerate(B_matrix):
            AXB[i][j] = min(a_val, b_val)
    return AXB

AXB = fuzzy_cartesian_product(A, B)

print("Fuzzy Cartesian Product (A × B):")
print(AXB)
def max_min_composition(RA, RB):
    RA = np.array(RA)
    RB = np.array(RB)

    X, Y = RA.shape
    Y2, Z = RB.shape

    if Y != Y2:
        print("Number of columns in RA must equal number of rows in RB")

    Result = np.zeros((X, Z))

    for i in range(X):
        for j in range(Z):
            max_val = 0
            for k in range(Y):
                temp = min(RA[i][k], RB[k][j])
                if temp > max_val:
                    max_val = temp
            Result[i][j] = max_val

    return Result

RA = np.array([[0.2, 0.8, 0.6],
               [0.5, 0.3, 0.9]])

RB = np.array([[0.7, 0.4],
               [0.1, 0.8],
               [0.5, 0.2]])

Result = max_min_composition(RA, RB)

print("Max–Min Composition (RA ○ RB):")
print(Result)