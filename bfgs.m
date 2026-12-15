function [X,F] = bfgs(fhandle,x,H,maxits,gtol,xtol)

n = length(x);

% preallocate memory for storing outputs
X = zeros(n, maxits+1);
F = zeros(1, maxits+1);

[f, g] = fhandle(x);
X(:,1) = x;
F(1) = f;

% wolfe condition parameters
beta = 0.9;
beta_prime = 1e-4; 

k=0;
s = Inf;

while k < maxits && norm(g,2) > gtol && norm(s,2) > xtol
    % compute search direction
    d = -H * g;

    % call wolfe line search to find step size
    [alpha,f_new,g_new] = wolfe(fhandle,x,f,g,d,beta_prime,beta);

    % calculate correction pair
    s = alpha * d;
    x = x + s;
    y = g_new - g;

    % inverse BFGS update
    rho = 1/(y'*s);
    Hy = H*y;
    H = H - rho*(Hy*s' + s*Hy') + rho*(1 + rho*(y'*Hy))*(s*s');

    % update function value and gradient
    f = f_new;
    g = g_new;
    
    % increment counter and store results
    k = k+1;
    X(:,k+1) = x;
    F(k+1) = f;

end

% remove unused preallocated entries
X = X(:,1:k+1);
F = F(1:k+1);

end



% Computes the minimum of f(x) using the BFGS Method
% Input:
% fhandle - function handle for the function and gradient evaluation
% x - initial guess
% H - initial approximation of Hessian
% maxits - maximum number of iterations
% gtol - tolerance for gradient
% xtol - tolerance for step
% xstar - true minimum
% Output:
% X - matrix containing iterates
% F - vector containing function value at each iteration