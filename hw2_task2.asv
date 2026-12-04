clear all;
close all; 
n=100;
e = ones(n,1);
A = -spdiags([e -6*e e], -1:1, n, n);
b = kron(ones(n/2,1),[0;1])+ones(n,1);
p=30;

[xmat,res_cgwithls]=my_cgwithls(A, b, p);
[x_cg,res_cg]=my_cg(A, b, p);
[x_gmres,res_gmres]=my_gmres(A, b, p);
semilogy(1:p,res_cg,'k*',1:p,res_gmres, 'bo',1:p,res_cgwithls, 'r+',LineWidth=1);
grid on 
xlabel('Iteration $p$',Interpreter='latex')
ylabel('$||Ax-b||_2$', Interpreter='latex')
legend('Method 1: CG', 'Method 2: GMRES', 'Method 3: CG with LSQ')
ylim([10^-17 10^3])
yticks(logspace(-17,3,5))
xticks(linspace(0,30,7))

figure
plot(1:p,res_cg,'k*',1:p,res_gmres, 'bo',1:p,res_cgwithls, 'r+',LineWidth=1);
grid on 
xlabel('Iteration $p$',Interpreter='latex')
ylabel('$||Ax-b||_2$', Interpreter='latex')
legend('Method 1: CG', 'Method 2: GMRES', 'Method 3: CG with LSQ')
ylim([0.1528 0.1532])
xlim([1.5 2.5])
yticks(linspace(0.1528,0.1532,5))
xticks(linspace(1.6,2.4,5))


function [xmat,res]=my_cgwithls(A, b, m)
n = length(b);
x=zeros(n,1);
r=b;
p=r;
res=zeros(m,1);
xmat=[];
for k=1:m
    rtr=r'*r;
    Ap=A*p;
    alp=rtr/(p'*Ap);
    x=x+(alp*p);
    r_old=r;
    r=r_old-(alp*Ap);
    beta=(r'*r)/(rtr);
    p=r+(beta*p);
    xmat(:,k)=x;
    AX=A*xmat;
    z=(AX'*AX)\(AX'*b);
    res(k)=norm((A*(xmat*z))-b);
end
end

function [x,res]=my_cg(A, b, m)
n = length(b);
x=zeros(n,1);
r=b;
p=r;
res=zeros(m,1);
for k=1:m
    rtr=r'*r;
    Ap=A*p;
    alp=rtr/(p'*Ap);
    x=x+(alp*p);
    r_old=r;
    r=r_old-(alp*Ap);
    beta=(r'*r)/(rtr);
    p=r+(beta*p);
    res(k)=norm((A*x)-b);
end
end



function [x_, res]=my_gmres(A, b, m)
n = length(b);
Q = zeros(n, m+1);
H = zeros(m+1, m);
Q(:,1) = b/norm(b);
e1=zeros(m+1,1);
e1(1)=1;
res=zeros(m,1);
for k=1:m
    w=A*Q(:,k);
    [h, beta, worth] = double_GS(Q,w,k);
    H(1:(k+1), k) = [h;beta];
    Q(:,k+1) = worth/beta;
    z_star=H(1:k+1,1:k)\(e1(1:k+1)*norm(b));
    x_=Q(:,1:k)*z_star;
    res(k)=norm((A*x_)-b);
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

