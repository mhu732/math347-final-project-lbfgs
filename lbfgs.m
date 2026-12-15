function [X,F] = lbfgs(fhandle,x,m,maxits,gtol,xtol)

n = length(x);

% preallocate memory for storing outputs
X = zeros(n, maxits+1);
F = zeros(1, maxits+1);

[f,g] = fhandle(x);
X(:,1) = x;
F(1) = f;

% wolfe condition parameters
beta = 0.9;
beta_prime = 1e-4;

% preallocate memory for correction pairs
S = zeros(n,m);
Y = zeros(n,m);
rho = zeros(1,m);
a = zeros(1,m);

k = 0;
s = Inf;

while k < maxits && norm(g,2) > gtol && norm(s,2) > xtol
    % number of available correction pairs
    p = min(k,m);

    % compute search direction
    q = g;

    % first loop of correction pairs
    for i = p:-1:1
        a(i) = rho(i)*(S(:,i)'*q);
        q = q - a(i)*Y(:,i);
    end

    % initial inverse Hessian approximation H0 = I
    r = q;

    % second loop of correction pairs
    for i = 1:p
        b = rho(i)*(Y(:,i)'*r);
        r = r + (a(i)-b)*S(:,i);
    end

    d = -r;

    % wolfe line search to find step size
    [alpha,f_new,g_new] = wolfe(fhandle,x,f,g,d,beta_prime,beta);

    % calculate correction pair
    s = alpha*d;
    x = x + s;
    y = g_new - g;

    % remove oldest correction pair if memory is full
    if k >= m
        S(:,1:m-1) = S(:,2:m);
        Y(:,1:m-1) = Y(:,2:m);
        rho(1:m-1) = rho(2:m);
    end

    % store newest correction pair
    j = min(k+1,m);
    S(:,j) = s;
    Y(:,j) = y;
    rho(j) = 1/(y'*s);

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
