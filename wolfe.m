function [alpha,f_new,g_new] = wolfe(fhandle,x,f,g,d,beta_prime,beta)

% initialize lower and upper bounds
alpha_low = 0;
alpha_up = 1;

% define line search functions
phi = @(alpha) fhandle(x + alpha*d);
psi = @(alpha) f + beta_prime*alpha*(g'*d);

% initial directional derivative
dphi0 = g'*d;

while true

    [f_up,g_up] = fhandle(x + alpha_up*d);

    if f_up > psi(alpha_up) || f_up > phi(alpha_low)

        while true

            alpha_mid = (alpha_up + alpha_low)/2;
            [f_mid,g_mid] = fhandle(x + alpha_mid*d);

            if f_mid > psi(alpha_mid) || f_mid > phi(alpha_low)

                alpha_up = alpha_mid;

            else

                if g_mid'*d >= beta*dphi0
                    alpha = alpha_mid;
                    f_new = f_mid;
                    g_new = g_mid;
                    return;
                end

                alpha_low = alpha_mid;

            end

        end

    end

    if g_up'*d >= beta*dphi0
        alpha = alpha_up;
        f_new = f_up;
        g_new = g_up;
        return;
    end

    alpha_up = 2*alpha_up;

end

end