setprecision(128)
using LinearAlgebra;
using Plots;
using GenericLinearAlgebra;
alpha=4;
B=([alpha 1 1; 1 3 0;1 0 2]);
x0=([1;1;1]);
#1a, power method 
c=eigen(B).values;
N=30;

function power_method(x0,A,N,c)
    lambda=0; #initializing, have to before using in the for loop
    v=0;#ditto!
    c_sorted=sort(c, by=abs, rev=true);
    conv_fac=BigFloat[];
    err=BigFloat[];
    for i =1:N
      w = A*x0; 
      v =w/norm(w);
      x0=v;
      lambda=v'*B*v; #i put in the loop to calculate the error for each iteration 
      err=[err; abs(maximum(c_sorted)-lambda) ];
      conv_fac=[conv_fac; (c_sorted[2]/c_sorted[1])^(2*i)];
    end
    for i =1:N
      if err[i]==0
        err[i]=eps(Float64)
      end
    end
 return lambda, v, err, conv_fac
end

lambda_p, v_p, error_p, conv_fact_p=  power_method(x0,B,N,c)
 plot(1:N, error_p,yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Power method",  linewidth=2,  color=:blue)
 display(plot!(1:N, conv_fact_p,yscale = :log10, grid=:true, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="theory",
     yticks=10.0 .^ (-40:2:0),
     xticks=(0:2:N),
  title="Eigenvalue error as a function of iterate for N=$N", linestyle=:dash, linewidth=1, dpi=1000, color=:red))
  
#1b, Inverse method 
mu=3;
function inverse_method(x0,A,N,c,mu)
    conv_fac=[];
    sorted_dist=sort((c.-mu), by=abs);
    lambda_closest=c[argmin(abs.(c.-mu))]; #from theory, the closest eigen value to mu
    lambda=0; #initializing, have to before using in the for loop
    v=0;#ditto!
    err=[];
    for k =1:N
      w = (A-I*mu)\x0; 
      v =w/norm(w);
      x0=v;
      lambda=v'*A*v;
      err=[err; abs(lambda_closest-lambda) ];
      conv_fac=[conv_fac; (sorted_dist[1]/sorted_dist[2])^(2*k)];
    end
    for i =1:N
      if err[i]==0
        err[i]=eps(Float64)
      end
    end
 return lambda, v, err,conv_fac
end
lambda_ii, v_ii, error_ii,conv_fac_ii=  inverse_method(x0,B,N,c,mu);
plot(1:N, error_p,yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Power method", linewidth=2, color=:blue)
display(plot!(1:N, error_ii,yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Inverse method",
     yticks=10.0 .^ (-46:4:0),
     xticks=1(0:2:N),
  title="Eigenvalue error as a function of iterate for N=$N", linewidth=2, color=:red, dpi=1000,));

plot(1:N, error_ii,yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Inverse method",
   linewidth=2, color=:blue);
display(plot!(1:N, conv_fac_ii,yscale = :log10, grid=:true, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Theory",
     yticks=10.0 .^ (-36:4:0),
     xticks=1(0:2:N),
  title="Eigenvalue error as a function of iterate for N=$N", linestyle=:dash, linewidth=1, dpi=1000, color=:red))
#1c, Rayleigh quotient iteration
N_rqi=10; #converges too fast, i had to reduce the iteration number
function RQI_method(x0,A,N,c)
    rqi_converge=0;
    lambda=[]; #initializing, have to before using in the for loop
    v=0;#ditto!
    err=[];
    conv_fac=[];
    mu_r=[(x0'*A*x0)/(x0'*x0)]; #calculating mu using Rayleigh quotient
    for k =1:N
      w = (A-I*mu_r[k])\x0; 
      v =w/norm(w);
      x0=v;
      lambda=[lambda; ((v'*A*v))];  #had to use big float to prevent rounding to 0, saved it as a vector here, cause i used it later down below 
      mu_r=[mu_r;lambda[end]];
    end
    rqi_converge=c[argmin(abs.(c.-lambda[end]))] #find out which eigenvalue it converges to 
    if A'== A 
      p=3;
    else
      p=2;
    end
    conv_fac=(abs.(mu_r[1:end-1].-rqi_converge)).^p; #theoretical convergence
    err=[err; abs.(rqi_converge.-lambda) ]; #error vector
    opt_plt=((abs.(lambda.-rqi_converge)))./((abs.(mu_r[1:end-1].-rqi_converge)).^p)
 return lambda, v, err, conv_fac, opt_plt
end
lambda_rqi, v_rqi, error_rqi, conv_fac_rqi= RQI_method(x0,B,N_rqi,c);
plot(1:N_rqi, error_rqi, yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="RQI",
  title="Eigenvalue error as a function of iterate for N=$N_rqi", linewidth=2, color=:blue)
display(plot!(1:N_rqi, conv_fac_rqi, yscale = :log10, grid=:true, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Theory",
     yticks=10.0 .^ (-60:5:0),
     xticks=1(0:1:N_rqi),
  title="Eigenvalue error as a function of iterate for N=$N_rqi", linestyle=:dash, linewidth=1,  dpi=1000, color=:red))
#1d, Perturbed matrix

B_pertub=BigFloat.(B) #i had to change the datatype of pertubed B to Float64 inorder to assign a decimal value to it 
B_pertub[2,1]=BigFloat(1.5);
d=eigvals(B_pertub); #new eigenvalues of perturbed matrix
lambda_rqi_pertubed, v_rqi_perturbed, error_rqi_perturbed, conv_fac_rqi_perturbed, opti_plt = RQI_method(x0,B_pertub,N_rqi,d);

plot(1:N_rqi, error_rqi_perturbed, yscale = :log10, grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="RQI Perturbed",
   linewidth=2, color=:blue)
display(plot!(1:N_rqi, conv_fac_rqi_perturbed, yscale = :log10, grid=:true, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Theory RQI perturbed",
     yticks=10.0 .^ (-600:10:0),
     xticks=1(0:1:N_rqi),
  title="Eigenvalue error as a function of iterate for N=$N_rqi", linestyle=:dash, linewidth=1,  dpi=1000, color=:red))
#1d, Perturbed matrix

display(plot(1:N_rqi, opti_plt,  grid=:true, marker = :circle, 
     xlabel = "iteration", 
     ylabel = "Error",
     label="Error constant",
     xticks=1(0:1:N_rqi),
  title="Optional plot showing the error constant in the pertubed matrix",  linewidth=2, color=:blue,dpi=1000, legend=:bottomright))