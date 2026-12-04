using LinearAlgebra, SparseArrays;
using Plots;
using GenericLinearAlgebra;
using MatrixDepot, Random
using Arpack;
nn=30;
Random.seed!(0);


function wathen(::Type{T}, nx::Integer, ny::Integer) where T
    e1 = T[6 -6 2 -8;-6 32 -6 20;2 -6 6 -6;-8 20 -6 32]
    e2 = T[3 -8 2 -6;-8 16 -8 20;2 -8 3 -8;-6 20 -8 16]
    e3 = [e1 e2; e2' e1]/45
    n = 3 * nx * ny + 2 * nx + 2 * ny + 1
    ntriplets = nx * ny * 64
    Irow = zeros(Int, ntriplets)
    Jrow = zeros(Int, ntriplets)
    Xrow = zeros(T, ntriplets)
    ntriplets = 0
    rho = 100 * rand(nx, ny)
    node = zeros(T, 8)

    for j = 1:ny
        for i = 1:nx

            node[1] = 3 * j * nx + 2 * i + 2 * j + 1
            node[2] = node[1] - 1
            node[3] = node[2] - 1
            node[4] = (3 * j - 1) * nx + 2 * j + i - 1
            node[5] = (3 * j - 3) * nx + 2 * j + 2 * i - 3
            node[6] = node[5] + 1
            node[7] = node[5] + 2
            node[8] = node[4] + 1

            em = convert(T, rho[i,j]) * e3

            for krow = 1:8
                for kcol = 1:8
                    ntriplets +=  1
                    Irow[ntriplets] = node[krow]
                    Jrow[ntriplets] = node[kcol]
                    Xrow[ntriplets] = em[krow, kcol]
                end
            end

        end
    end
    return sparse(Irow, Jrow, Xrow, n, n)
end
A = wathen(Float64,nn,nn)
b=randn(size(A, 1) );
 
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
function Krylov_matrix(b,m)
    Krylov=b;
    w=b;
    for i =1:m-1
      w = A*w; 
      q=norm(w)
      Krylov=[Krylov w/q];
    end
 return Krylov
end

function compute(A_)
f=[];
g=[];
eig_arnodi=[];
x_ticks=0;
scatter(legend = false,
    xlabel = "m", 
     ylabel = "Real part of Eigenvalue approx.", color=:pink)
for m=1:1:80
    H,Q= Arnoldi(A_, b, m, double_GS);
    Km=Krylov_matrix(b,m);
    Prim_eigval=eigen((Km'*Km)\(Km'*A_*Km)).values; #i used backslash for faster compute
    Hm_eigval=eigen(H[1:end-1,:]).values;
    push!(eig_arnodi,Hm_eigval)
    f=scatter!(m*(ones(length(Hm_eigval))),real(Hm_eigval), label= m == 10 && "Arnoldi",legend = false,
    xlabel = "m", 
     ylabel = "Real part of Eigenvalue approx.",
     title="Comparison between Arnoldi and Primitive Arnoldi",  markersize=2.5, color=:black)
    scatter!(m*(ones(length(Prim_eigval))),real(Prim_eigval),label= m == 10 && "Primitive Arnoldi", markersize=1.5, markershape=:xcross, markerstrokewidth=1, ylims=(0,500), color=:red)
    x_ticks=m;
end
f=scatter!(xticks=(0:10:x_ticks), legend=:topleft, dpi=1000) #i had to increase picture quality, it was too clustered and messy
display(f)

return eig_arnodi
end
eig_arn=compute(A);

check=eigs(A)[1];

