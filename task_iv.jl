using LinearAlgebra
using MAT, SparseArrays
using Plots
using Optim
using Random
using SparseArrays

Random.seed!(0)

function load_b_wedge_from_file()
    B_wedge = matread("Bwedge.mat")["B"]
    return B_wedge
end

function arnoldi(A, b, m)
    n = length(b)

    T = promote_type(eltype(A), eltype(b))

    Q = zeros(T, n, m+1)
    H = zeros(T, m+1, m)

    Q[:,1] = b/norm(b)

    t0 = 0
    t1 = 0

    for k=1:m
        w=A*Q[:,k] # Matrix-vector product with last element
        ### Orthogonalize w against columns of Q
        # replace this with a orthogonalization
        h, beta, worth = double_GS(Q,w,k);
        ### Put Gram-Schmidt coefficients into H
        H[1:(k+1), k] = [h;beta];
        ### normalize
        Q[:,k+1] = worth/beta;
    end
    return eigvals(H[1:m, 1:m])
end

function shift_invert_arnoldi(A, b, m, mu)
    n = length(b)

    T = promote_type(eltype(A), eltype(b), typeof(mu))
    Q = zeros(T, n, m+1)
    H = zeros(T, m+1, m)
    Q[:, 1] = b/norm(b)
    Id = sparse(1.0I,n,n)
    F = lu(A .- mu .* Id) # F.L and F.U to get upper and lower matrix
    for k=1:m
        w = F \ Q[:,k]
        h, beta, worth = double_GS(Q, w, k)
        Q[:,k+1] = worth / beta
        H[1:k, k] = h
        H[k+1, k] = beta
    end
    return eigvals(H[1:m, 1:m])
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

function get_fast_convergence_values(eigen_values)
    fast_convergence = ComplexF64[]
    for eigen_value in eigen_values
        if eigen_value.re > 0 || eigen_value.re < -40
            push!(fast_convergence, eigen_value)
        end
    end
    return fast_convergence
end


# TODO: Implement
function get_convergence_circle(eigen_values, eigen_value)

    return center, radius, alpha
end

function get_eigenvalue_errors(ritz_vals_vec, eigen_values)
    errors_vec = Vector{Vector{Float64}}()

    for ritz_vals in ritz_vals_vec 
        errors = [minimum(abs.(eigen_values .- theta)) for theta in ritz_vals]
        push!(errors_vec, errors)
    end
    return errors_vec
end

function get_distance_to_closest_ritz_val(eigenvalue, ritz_vals_vec)
    errors_vec = Vector{Vector{Float64}}()

    for ritz_vals in ritz_vals_vec
        errors = [minimum(abs.(eigenvalue .- theta)) for theta in ritz_vals]
        push!(errors_vec, errors)
    end
    return errors_vec
end

function plot_results(eigen_values, fastest_convergence, convergence_circles, ritz_vals_vec, m_vals)
    p = scatter(
        eigen_values,
        label = "All eigenvalues",
        color = :blue,
        markersize = 7,
        marker = :circle,
        aspect_ratio = :equal,
        markerstrokecolor = :match,
        markerstrokewidth = 0
    )

    scatter!(
        p,
        fastest_convergence,
        label = "Fast convergence",
        color = :red,
        markersize = 7,
        markerstrokecolor = :match,
        markerstrokewidth = 0
    )

    # for convergence_circle in convergence_circles
    #     center = convergence_circle[1]
    #     radius = convergence_circle[2]
    #     theta = range(0, 2pi, length=300)

    #     real_part = center.re .+ radius .* cos.(theta)
    #     imaginary_part = center.im .+ radius .* sin.(theta)

    #     plot!(p, real_part, imaginary_part,
    #         linestyle = :dash,
    #         label = "alpha = $(round(convergence_circle[3], digits=2))",
    #         markerstrokecolor = :match,
    #         markerstrokewidth = 0
    #     )
    # end
    
    # colors = palette(:tab10)

    # for (i, ritz_vals) in enumerate(ritz_vals_vec)
    #     scatter!(
    #         p,
    #         ritz_vals,
    #         label = "m = $(m_vals[i])",
    #         markersize = 4,
    #         marker = :dot,
    #         color = colors[mod1(i, length(colors))],
    #         markerstrokecolor = :match,
    #         markerstrokewidth = 0
    #     )
    # end

    display(p)

end

function plot_eigenvalue_errors(errors_vec, m_vals)

    min_errors = [minimum(errors) for errors in errors_vec]

    p = plot(
        m_vals,
        min_errors,
        linewidth = 2,
        marker = :star5,
        markersize = 6,
        yscale = :log10,
        xlabel = "Arnoldi iterations (m)",
        ylabel = "Minimum eigenvalue error",
        title = "Arnoldi eigenvalue convergence",
        label = "Minimum error",
        legend = :topright,
        markerstrokecolor = :match,
        markerstrokewidth = 0
    )

    display(p)
end

function plot_transformed_eigenvalues(eigenvals, sigma)
    p = scatter(
        eigenvals,
        title = "Shift-inverted eigenvalues, sigma = $(sigma.re) + $(sigma.im)i",
        label = "All eigenvalues",
        color = :blue,
        markersize = 7,
        marker = :circle,
        aspect_ratio = :equal,
        markerstrokecolor = :match,
        markerstrokewidth = 0
    )
    wanted_eigenval = [eigenvals[994]]
    scatter!(
        p, 
        wanted_eigenval,
        color = :red,
        markersize = 7,
        marker = :circle,
        label="Wanted eigenvalue",
        legend = :bottomright,
        markerstrokecolor = :match,
        markerstrokewidth = 0
    )
    display(p)
end


function main()
    B_wedge = load_b_wedge_from_file()
    eigen_values = eigvals(B_wedge)
    fastest_convergence = get_fast_convergence_values(eigen_values)
    convergence_circles = Tuple{ComplexF64, Float64, Float64}[]
    get_convergence_circle(eigen_values, fastest_convergence[2])
    for i=1:3
        push!(convergence_circles, get_convergence_circle(eigen_values, fastest_convergence[i]))
    end

    n = size(B_wedge, 1) 
    b = randn(n)
    m_vals = [2,4,8,10,20,30,40]
    ritz_vals_vec = Vector{Vector{ComplexF64}}()
    for m in m_vals
        ritz_vals = arnoldi(B_wedge, b, m)
        push!(ritz_vals_vec, ritz_vals)
    end
    errors_vec = get_eigenvalue_errors(ritz_vals_vec, eigen_values)
    plot_results(eigen_values, fastest_convergence, convergence_circles, ritz_vals_vec, m_vals)
    plot_eigenvalue_errors(errors_vec, m_vals)

    # Part d

    sigmas = [-10 + 0im, -7 + 2im, -9.8 + 1.5im]
    for sigma in sigmas
        transformed_eigen_values = 1 ./ (eigen_values .- sigma)
        plot_transformed_eigenvalues(transformed_eigen_values, sigma)
        shift_invert_ritz_vals_vec = Vector{Vector{ComplexF64}}()
        for m in m_vals
            shift_invert_ritz_vals = shift_invert_arnoldi(B_wedge, b, m, sigma)
            push!(shift_invert_ritz_vals_vec, shift_invert_ritz_vals)
        end
        transformed_errors_vec = get_distance_to_closest_ritz_val(transformed_eigen_values[994], shift_invert_ritz_vals_vec)
        plot_eigenvalue_errors(transformed_errors_vec, m_vals)
        min_errors = [minimum(errors) for errors in transformed_errors_vec]
        println(sigma)
        println("m=10")
        println(min_errors[4])
        println("m=20")
        println( min_errors[5])
        println("m=30")
        println(min_errors[6])
    end
    

end

main()