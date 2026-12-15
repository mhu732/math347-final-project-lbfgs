function [f,g] = Rosenbrock(x)

n = length(x);

f = 0;
g = zeros(n,1);

for i = 1:n-1

    t = x(i+1) - x(i)^2;

    % Objective function
    f = f + 100*t^2 + (1-x(i))^2;

    % Gradient
    g(i) = g(i) - 400*x(i)*t + 2*(x(i)-1);
    g(i+1) = g(i+1) + 200*t;

end

end