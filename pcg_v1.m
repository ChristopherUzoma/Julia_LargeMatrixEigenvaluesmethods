% SF2524
% m steps of preconditioned CG with preconditioner T
% This version is not optimized
% Set compute_residual =0 if timing is important
function [x,rv] = pcg_v1(A,b,m,T,compute_residual)
    x = zeros(length(b),1);
    r = b; p = T\r; 
    rv = zeros(m,1); % bookkeeping of residual

    for k = 1:m
        rr = r'*(T\r);
        alpha = rr/(p'*(A*p));
        x = x + alpha*p;
        r = r - alpha*(A*p);
        beta = r'*(T\r)/rr;
        p = (T\r) + beta*p;

        if (compute_residual)
           rv(k) = norm(A*x - b)/norm(b);
        end        
    end
end