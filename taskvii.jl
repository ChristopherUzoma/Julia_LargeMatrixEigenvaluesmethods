using LinearAlgebra
using MAT, SparseArrays
using Plots
using Statistics
using BenchmarkTools
using Random

Random.seed!(0)

function load_olivetti_faces_from_file()
    data = matread("olivetti_faces.mat") 
    faces = data["faces"]
    return faces
end

function plot_face_grayscale(olivetti_faces, index)
    p = heatmap(
        olivetti_faces[:,:,index],
        color = :grays,
        aspect_ratio = :equal,
        yflip=true,
        axis = false,
        colorbar=false
    )
    display(p)
end

function form_C_given_Xc(Xc)
    m = size(Xc, 2)
    C = (Xc * Xc') / (m - 1)
    return C
end

function compute_Cbs(C, bs)
    Cbs = []
    for b in bs
        push!(Cbs, C * b)
    end
    return(Cbs)
end

function compute_XcXcTbs(Xc, bs)
    XcXcTbs = []
    for b in bs
        push!(XcXcTbs, Xc * (Xc' * b))
    end
    return XcXcTbs
end

function power_method(b, C, n)
    lambdas = zeros(n)
    b = b / norm(b)
    for i = 1:n
        w = C * b
        b = w / norm(w)
        lambda = b' * C * b
        lambdas[i] = lambda
    end
    return lambdas, b
end

function Xc_power_method(b, Xc, n)
    m = size(Xc, 2)
    lamdbas = zeros(n)

    b = b / norm(b)

    for i=1:n
        w = Xc * (Xc' * b) / (m - 1)
        b = w / norm(w)

        lambda = b' * Xc * (Xc' * b) / (m - 1)
        lamdbas[i] = lambda
    end
    return lamdbas, b
end

function arnoldi(Xc, b, m; nev)
    n = length(b)

    T = promote_type(eltype(Xc), eltype(b))

    Q = zeros(T, n, m+1)
    H = zeros(T, m+1, m)

    Q[:,1] = b/norm(b)

    residuals = fill(NaN, nev, m)

    for k=1:m
        w=Xc * (Xc' * Q[:, k]) / (n - 1) # Efficient computation of C * Q[:, k]
        ### Orthogonalize w against columns of Q
        # replace this with a orthogonalization
        h, beta, worth = double_GS(Q,w,k);
        ### Put Gram-Schmidt coefficients into H
        H[1:(k+1), k] = [h;beta];

        ### normalize
        Q[:,k+1] = worth/beta;

        if k >= nev
            F = eigen(Symmetric(H[1:k, 1:k]))

            idx = sortperm(F.values, rev = true)[1:nev]

            lambda = F.values[idx]
            Y = F.vectors[:, idx]

            V = Q[:, 1:k] * Y

            for j in 1:nev
                Cv = Xc * (Xc' * V[:, j]) / (n - 1)

                residuals[j, k] = norm(Cv - lambda[j] * V[:, j]) / norm(Cv)
            end
        end
    end

    F = eigen(Symmetric(H[1:m, 1:m]))
    idx = sortperm(F.values, rev = true)[1:nev]

    lambda = F.values[idx]
    V = Q[:, 1:m] * F.vectors[:, idx]
    return lambda, V, residuals[:, 1:m]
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

function plot_results_c(errors1, errors2, n, b2)
    p = plot(
        1:n,
        errors1,
        yscale = :log10,
        label = "Standard power method",
        xlabel = "Iteration i",
        ylabel = "Relative eigenvalue error",
        marker = :circle
    )

    plot!(
        p,
        1:n,
        errors2,
        label = "Covariance structure",
        marker = :square
    )

    display(p)

    p1 = heatmap(reshape(b2, 64, 64),
        color = :grays,
        aspect_ratio = :equal,
        yflip = true,
        axis = false,
        colorbar = false,
        title = "Largest Eigenface"
    )
    display(p1)
end

function plot_results_d(residuals, V)
    p1 = plot(
        xlabel = "Arnoldi iteration",
        ylabel = "Relative residual",
        yscale = :log10,
        title = "Arnoldi convergence",
        legend = :best
    )

    for i in 1:5
        plot!(
            p1,
            1:size(residuals, 2),
            residuals[i, :],
            label = "Eigenvalue $i",
            marker = :circle
        )
    end

    display(p1)

    p2 = plot(layout=(1, 5), size=(1200, 300))

    for i in 1:5
        heatmap!(
            p2[i],
            reshape(V[:, i], 64, 64),
            color = :grays,
            aspect_ratio = :equal,
            yflip = true,
            axis = false,
            colorbar = false,
            title = "Eigenface $i"
        )
    end

    display(p2)
end

function plot_results_f(residuals20, V20)
    p1 = plot(
        xlabel = "Arnoldi iteration",
        ylabel = "Relative residual",
        yscale = :log10,
        title = "Arnoldi convergence",
        legend = :best
    )

    for i in 1:20
        plot!(
            p1,
            1:size(residuals20, 2),
            residuals20[i, :],
            label = "Eigenvalue $i",
            marker = :circle
        )
    end
    display(p1)

    p = plot(layout=(4, 5), size=(1000, 800))

    for i in 1:20
        heatmap!(
            p[i],
            reshape(V20[:, i], 64, 64),
            color = :grays,
            aspect_ratio = :equal,
            yflip = true,
            axis = false,
            colorbar = false,
            title = "Eigenface $i"
        )
    end

    display(p)

    p2 = plot(layout=(4, 5), size=(1000, 800))

    for i in 1:20
        heatmap!(
            p2[i],
            reshape(-V20[:, i], 64, 64),
            color = :grays,
            aspect_ratio = :equal,
            yflip = true,
            axis = false,
            colorbar = false,
            title = "Eigenface $i"
        )
    end

    display(p2)
end

function main()

    # part A
    olivetti_faces = load_olivetti_faces_from_file()
    plot_face_grayscale(olivetti_faces, 22)

    # Preprocessing
    X = reshape(olivetti_faces, 64*64, 400)
    x_mean = mean(X, dims=2)
    Xc = X .- x_mean

    # part B
    println("Size Xc:")
    println(size(Xc))
    println("Forming C:")
    C = @btime form_C_given_Xc($Xc)
    println("Size C:")
    println(size(C))
    println("Computing Cb for 100 different vectors b, given C")
    b_size = size(Xc, 1)
    bs = [randn(b_size) for _ in 1:100]
    Cbs = @btime compute_Cbs($C, $bs)
    println("Computing Xc(Xc'b) for 100 different vectors b, given Xc")
    XcXcTbs = @btime compute_XcXcTbs($Xc, $bs)

    # part C
    b = ones(b_size)
    n = 30
    println("Power method with C matrix")
    lambdas1, b1 = @btime power_method($b, $C, $n)
    println("Power method without C matrix")
    lambdas2, b2 = @btime Xc_power_method($b, $Xc, $n)
    F = eigen(Symmetric(C))
    lambda_star = maximum(F.values)
    errors1 = abs.(lambdas1 .- lambda_star) ./ abs(lambda_star)
    errors2 = abs.(lambdas2 .- lambda_star) ./ abs(lambda_star)
    plot_results_c(errors1, errors2, n, b2)

    # part D
    lambda_d, V, residuals = arnoldi(Xc, b, 100; nev = 5)
    plot_results_d(residuals, V)

    # part F
    lambda_d20, V20, residuals20 = arnoldi(Xc, ones(4096), 100; nev=20)
    plot_results_f(residuals20, V20)
end

main()