%Running the  heatsink build matrices script to generate the required matrices
clear all;
heatsink_build_matrices
%b
time_vec=[];
for i=1:20
    tic
    A*x; %matrix vector product here
    time_vec(i)=toc;
end

time=mean(time_vec);

%c
n=size(x,1);
plot_heatsink(x,'heatsink_exercise_ref1.mat')
x_ =293*ones(n, 1);
figure
plot_heatsink(x_,'heatsink_exercise_ref1.mat')
%d
time_bs_vec=[];
for i=1:20
    tic
    A\rhs; %matrix vector product here
    time_bs_vec(i)=toc;
end
time_bs=mean(time_bs_vec);

%e
load('heatsink_precond_ref1.mat');
%loading the template preconditioner and using it checking error and timing
%speeds here 

template_err=[];
D=spdiags(diag(A),0,n,n);
Diag_err=[];

for i=1:10
    z=rand(n,1);
    Az=A*z; 
    template_err(i)=norm(T2\(T1\Az)-z)/norm(Az);
    Diag_err(i)=norm(D\Az-z)/norm(Az);

    if Diag_err(i)< template_err(i)
        disp('Diagonal preconditioner is more accurate')
    else
        disp('Template preconditioner is more accurate')
    end 
    % computational timing using a matrix vector product as in part b;
    % preconditioner *A*z
    timer_temp_vec=[];
    timer_diag_vec=[];
    for z=1:20
        tic 
        T2\(T1\Az);
        timer_temp_vec(z)=toc;
        tic 
        D\Az;
        timer_diag_vec(z)=toc;
    end
    timer_temp=mean(timer_temp_vec);
    timer_diag=mean(timer_diag_vec);
    if timer_temp< timer_diag
        disp('Template preconditioner is faster')
    else
        disp('Diagonal preconditioner is faster')
    end

end

%f
res_bs=norm(A*x-rhs)/norm(rhs); %residual for backslash
m=100;
[~,res_gmres_template]=my_gmres_prec_template(A, rhs, m, T1,T2,1);
[cpu_gmres_template,~]=my_gmres_prec_template(A, rhs, m, T1,T2,0);
[~,res_diag_gmres]=my_gmres_prec_diag(A, rhs, m, D,1);
[cpu_gmres_diag,~]=my_gmres_prec_diag(A, rhs, m, D,0);


[~,~,res_pcg_diag] = pcg_diag(A,rhs,m,D,1);
[cpu_pcg_diag,~,~] = pcg_diag(A,rhs,m,D,0);
[~,~,res_pcg_template] = pcg_template(A,rhs,m,T2,T1,1);
[cpu_pcg_template,~,~] = pcg_template(A,rhs,m,T2,T1,0);

fprintf('The backslash CPU_time is %d and the error is %d \n', time_bs, res_bs)
fprintf('The GMRES with precond D  CPU_time at iterate 50 is %d and the error is %d \n',cpu_gmres_diag(m/2), res_diag_gmres(m/2))
fprintf('The GMRES with precond D  CPU_time at iterate 100 is %d and the error is %d \n', cpu_gmres_diag(m), res_diag_gmres(m))
fprintf('The GMRES with precond M  CPU_time at iterate 50 is %d and the error is %d \n',cpu_gmres_template(m/2), res_gmres_template(m/2))
fprintf('The GMRES with precond M  CPU_time at iterate 100 is %d and the error is %d \n', cpu_gmres_template(m), res_gmres_template(m))

fprintf('The PCG with precond D  CPU_time at iterate 50 is %d and the error is %d \n',cpu_pcg_diag(m/2), res_pcg_diag(m/2))
fprintf('The PCG with precond D  CPU_time at iterate 100 is %d and the error is %d \n', cpu_pcg_diag(m), res_pcg_diag(m))
fprintf('The PCG with precond M  CPU_time at iterate 50 is %d and the error is %d \n',cpu_pcg_template(m/2), res_pcg_template(m/2))
fprintf('The PCG with precond M  CPU_time at iterate 100 is %d and the error is %d \n', cpu_pcg_template(m), res_pcg_template(m))


figure
semilogy(1:m,res_diag_gmres,'k--',1:m,res_gmres_template,'r-',1:m,res_pcg_diag,'b-.',1:m,res_pcg_template,'g-')
legend('GMRES with precond D', 'GMRES with precond M','PCG with precond D', 'PCG with precond M')
grid on;
ylim([10^-14 10^1]);
xlabel('Iteration')
ylabel('$||Ax-b||_2/||b||$', Interpreter='latex')
yticks(logspace(-14,1,6))


function [Cpu_time,x,rv] = pcg_template(A,b,m,T2,T1,compute_residual)
x = zeros(length(b),1);
r = b; z = T2\(T1\r); p=z;
rv = zeros(m,1); % bookkeeping of residual
Cpu_time=zeros(m,1);
t1=tic;
for k = 1:m
    rr = r'*z;
    Ap=A*p;
    alpha = rr/(p'*(Ap));
    x = x + alpha*p;
    r = r - alpha*(Ap);
    z=T2\(T1\r);
    beta = r'*z/rr;
    p = z + beta*p;

    if (compute_residual)
        rv(k) = norm(A*x - b)/norm(b);
    end 
    Cpu_time(k)=toc(t1);
end
end

function [Cpu_time,x,rv] = pcg_diag(A,b,m,T,compute_residual)
x = zeros(length(b),1);
r = b; z = T\r; p=z;
rv = zeros(m,1); % bookkeeping of residual
Cpu_time=zeros(m,1);
t1=tic;
for k = 1:m
    rr = r'*z;
    Ap=A*p;
    alpha = rr/(p'*(Ap));
    x = x + alpha*p;
    r = r - alpha*(Ap);
    z=T\r;
    beta = r'*z/rr;
    p = z + beta*p;

    if (compute_residual)
        rv(k) = norm(A*x - b)/norm(b);
    end 
    Cpu_time(k)=toc(t1);
end
end

function [Cpu_time,res]=my_gmres_prec_template(A, b, m, T1,T2,calc_cpu_time)
n = length(b);
c=T2\(T1\b);
Q = zeros(n, m+1);
H = zeros(m+1, m);
Q(:,1) = c/norm(c);
e1=zeros(m+1,1);
e1(1)=1;
res=zeros(m,1);
Cpu_time=zeros(m,1);
t1=tic;
for k=1:m
    w=T2\(T1\(A*Q(:,k)));
    [h, beta, worth] = double_GS(Q,w,k);
    H(1:(k+1), k) = [h;beta];
    Q(:,k+1) = worth/beta;
    z_star=H(1:k+1,1:k)\(e1(1:k+1)*norm(c));
    x=Q(:,1:k)*z_star;
    if (calc_cpu_time)
       res(k) = norm(A*x-b)/norm(b);
    end
    Cpu_time(k)=toc(t1);
end
end
function [Cpu_time,res]=my_gmres_prec_diag(A, b, m, D,calc_cpu_time)
n = length(b);
c=D\b;
Q = zeros(n, m+1);
H = zeros(m+1, m);
Q(:,1) = c/norm(c);
e1=zeros(m+1,1);
e1(1)=1;
res=zeros(m,1);
Cpu_time=zeros(m,1);
t1=tic;
for k=1:m
    w=D\(A*Q(:,k));
    [h, beta, worth] = double_GS(Q,w,k);
    H(1:(k+1), k) = [h;beta];
    Q(:,k+1) = worth/beta;
    z_star=H(1:k+1,1:k)\(e1(1:k+1)*norm(c));
    x=Q(:,1:k)*z_star;
    if (calc_cpu_time)
       res(k) = norm(A*x-b)/norm(b);
    end
    Cpu_time(k)=toc(t1);
end
end

function [ h, beta, z]=double_GS(Q, w, k)
Qk =  Q(:, 1:k);
h = Qk' * w;
z = w - Qk * h;
g = Qk' * z;
z = z - Qk * g;
h = h + g;
beta = norm(z);
end

