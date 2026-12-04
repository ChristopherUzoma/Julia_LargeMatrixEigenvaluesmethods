close all;
sgm=100;
n=length(K);
x=ones(n,1);
%{
plot_mustang(x, 0, geometry)
figure
spy(K);
figure
spy(M,'r');
%}
tic
y=(K-(sgm*M))\x;
time=toc;
op_inten=10/time;
mu1=1e4;
mu2=4e4;
mu3=5e4;

function  [lam, v, res]=inverse_method(K,M,mu,x,N)
x=x/norm(x);
res=zeros(N,1);
for i =1:N
    q=M*x;
    w = (K-(mu*M))\q; 
    v =w/norm(w);
    x=v;
    lam=v'*K*v/(v'*M*v);
    res(i)= norm((K*v)-(lam*(M*v)));
    
end
end



N=30;
[lambda1,v1,residual1]=inverse_method(K,M,mu1,x,N);
[lambda2,v2,residual2]=inverse_method(K,M,mu2,x,N);
[lambda3,v3,residual3]=inverse_method(K,M,mu3,x,N);
figure
semilogy(1:N,residual1);
ylabel("residual error")
xlabel('iterations')
title('Inverse iterations with shift;', num2str(mu1))
grid on;
figure
semilogy(1:N,residual2);
ylabel("residual error")
xlabel('iterations')
title('Inverse iterations with shift;', num2str(mu2))
grid on;
figure
semilogy(1:N,residual3);
ylabel("residual error")
xlabel('iterations')
title('Inverse iterations with shift;', num2str(mu3))
grid on;




%%

function [resid,H_m]=shift_invert_arnoldi(A, b, m, mu,M)
n = length(b);
resid=zeros(n,m);
Q = zeros( n, m+1);
H = zeros( m+1, m);
Q(:, 1) = b/norm(b);
[L,U,P] = lu(A - mu * M);
res_T=zeros(m,1)
for k=1:m
    j=P*(M*Q(:,k));
    o=(L\j);
    w = U \o;
    [h,beta,worth]= double_GS(Q, w, k);
    Q(:,k+1) = worth / beta;
    H(1:k, k) = h;
    H(k+1, k) = beta;
    [S,Theta] = eig(H(1:k,1:k));
    res_T(k)  = abs(H(k+1,k) * S(k,:)).';   
end
H_m=H(1:m, 1:m);
end

function [h, beta, z]=double_GS(Q, w, k)
Qk = Q(:, 1:k);
h = Qk' * w;
z = w - Qk * h;
g = Qk' * z;
z = z - Qk * g;
h = h + g;
beta = norm(z);
end
m=10;
[arnodires,H_lambda]=shift_invert_arnoldi(K, x, m, mu1,M)
arnoldi_eigs=(1./eig(H_lambda))+mu1;
plot_mustang(v3, 0, geometry)