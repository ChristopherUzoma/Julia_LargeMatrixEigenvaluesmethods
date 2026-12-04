using LinearAlgebra, SparseArrays;
using Plots;
using GenericLinearAlgebra;
using MatrixDepot, Random
using Arpack;
n=100;
e = ones(n,1);
A = -spdiagm([e -6*e e], -1:1, n, n)
b = kron(ones(n/2,1),[0;1])+ones(n,1);
