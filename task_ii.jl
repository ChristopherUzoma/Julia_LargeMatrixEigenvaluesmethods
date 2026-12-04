using LinearAlgebra
using Random
using MAT, SparseArrays
using BenchmarkTools

function Arnoldi(A, b, m, gs_method)
    n = length(b)

    Q = zeros(n, m+1)
    H = zeros(m+1, m)

    Q[:,1] = b/norm(b)

    t0 = 0
    t1 = 0

    for k=1:m
        w=A*Q[:,k] # Matrix-vector product with last element
        ### Orthogonalize w against columns of Q
        # replace this with a orthogonalization
        h, beta, worth = gs_method(Q,w,k);
        ### Put Gram-Schmidt coefficients into H
        H[1:(k+1), k] = [h;beta];
        ### normalize
        Q[:,k+1] = worth/beta;
    end

    return H, Q
end

function GS_for(Q, w, k)
    h = zeros(k)
    for i=1:k
        h[i] = (@view Q[:,i])'*w
    end
    z = w
    for i=1:k
        z = z - h[i] * (@view Q[:,i])
    end
    beta = norm(z)
    return h, beta, z
end

function GS_mv(Q, w, k)
    Qk = @view Q[:, 1:k]
    h = Qk' * w
    z = w - Qk * h
    beta = norm(z)
    return h, beta, z
end

function mod_GS(Q, w, k)
    h = zeros(k)
    z = w
    for i = 1:k
        h[i] = (@view Q[:,i])'*z
        z = z-h[i]* @view Q[:,i] 
    end
    beta = norm(z)
    return h, beta, z
end

function double_GS(Q, w, k)
    Qk = @view Q[:, 1:k]
    h = Qk' * w
    z = w - Qk * h
    g = Qk' * z
    z = z - Qk * g
    h = h + g
    beta = norm(z)
    return h, beta, z
end

function triple_GS(Q, w, k)
    Qk = @view Q[:, 1:k]
    h = Qk' * w
    z = w - Qk * h
    g = Qk' * z 
    z = z - Qk * g
    h = h + g
    f = Qk' * z 
    z = z - Qk * f
    h = h + f
    beta = norm(z)
    return h, beta, z
end

function main()
    # Investigate how the performance of different Gram-Schmidt orthogonalizations when combined with arnoldi-method

    # -------------- Part A ---------------
    Random.seed!(0)
    m = 100
    A = matread("wathen.mat")["A"]  
    n = size(A, 1) 
    b = randn(n)
    # ChatGPT was used to convert the MATLAB commands in the assignment to Julia
    GS_methods = (GS_for, triple_GS, GS_mv, mod_GS, double_GS)
    for gs_method in GS_methods
        print(gs_method)
        print("\n")

        # Call for Arnoldi method here
        H, Q = @btime Arnoldi($A, $b, $m, $gs_method)

        orth_size = size(Q'*Q, 1)
        orth = norm(Q'*Q - Matrix(I, orth_size, orth_size))
        print("Orth = ")
        print(orth)
        print("\n")
        print("---------------\n")
    end
    
end

main()