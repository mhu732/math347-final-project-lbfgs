clear;
clc;
close all;

% parameters
n_values = [10, 20, 50, 100, 150, 200, 300, 400, 500];
m_values = [3, 5, 10]; % for l-bfgs

maxits = 20000;
gtol = 1e-6;
xtol = 1e-10;

% initialize arrays
its_bfgs = zeros(length(n_values), 1);
time_bfgs = zeros(length(n_values), 1);

its_lbfgs = zeros(length(n_values), length(m_values));
time_lbfgs = zeros(length(n_values), length(m_values));

% test different numbers of variables
for i = 1:length(n_values)

    n = n_values(i);

    x0 = repmat([-1.2; 1], n/2, 1);
    H0 = eye(n);

    % BFGS
    for j = 1:5

        t = tic;
        [X_bfgs, F_bfgs] = bfgs(@Rosenbrock, x0, H0, ...
                                 maxits, gtol, xtol);
        runs_bfgs(j) = toc(t);

    end

    time_bfgs(i) = median(runs_bfgs);
    its_bfgs(i) = size(X_bfgs, 2) - 1;

    fprintf('n = %d\n', n);
    fprintf('BFGS final f: %.6e\n', F_bfgs(end));

    % L-BFGS with different memory sizes
    for k = 1:length(m_values)

        m = m_values(k);

        for j = 1:5

            t = tic;
            [X_lbfgs, F_lbfgs] = lbfgs(@Rosenbrock, x0, m, ...
                                        maxits, gtol, xtol);
            runs_lbfgs(j) = toc(t);

        end

        time_lbfgs(i,k) = median(runs_lbfgs);
        its_lbfgs(i,k) = size(X_lbfgs, 2) - 1;

        fprintf('L-BFGS (m=%d) final f: %.6e\n', m, F_lbfgs(end));

    end

    fprintf('\n');

end

% average time per iteration (milliseconds)
avg_bfgs = (time_bfgs ./ its_bfgs) * 1000;
avg_lbfgs = (time_lbfgs ./ its_lbfgs) * 1000;

% display iteration counts
iterations = table(n_values', its_bfgs, its_lbfgs(:,1), its_lbfgs(:,2), its_lbfgs(:,3), 'VariableNames', {'n', 'BFGS', 'LBFGS_m3',  'LBFGS_m5', 'LBFGS_m10'});

disp('Number of Iterations')
disp(iterations)

% Display average iteration times
avg_time = table(n_values', avg_bfgs, avg_lbfgs(:,1), avg_lbfgs(:,2), avg_lbfgs(:,3), 'VariableNames', {'n', 'BFGS', 'LBFGS_m3','LBFGS_m5', 'LBFGS_m10'});

disp('Average Time per Iteration (ms)')
disp(avg_time)

% Display total computational times
total_time = table(n_values', time_bfgs, time_lbfgs(:,1), time_lbfgs(:,2), time_lbfgs(:,3),'VariableNames', {'n', 'BFGS', 'LBFGS_m3', 'LBFGS_m5', 'LBFGS_m10'});

disp('Total Computational Time (seconds)')
disp(total_time)

% Figure 1: Number of iterations
figure
plot(n_values, its_bfgs, '-^b', 'LineWidth', 1.5)
hold on
plot(n_values, its_lbfgs(:,1), '-or', 'LineWidth', 1.5)
plot(n_values, its_lbfgs(:,2), '-og', 'LineWidth', 1.5)
plot(n_values, its_lbfgs(:,3), '-om', 'LineWidth', 1.5)

xlabel('Number of Variables (n)')
ylabel('Number of Iterations')
title('Number of Iterations vs. Number of Variables')
legend('BFGS', 'L-BFGS (m=3)', 'L-BFGS (m=5)','L-BFGS (m=10)', 'Location', 'best')
grid on

% Figure 2: Average iteration time
figure
plot(n_values, avg_bfgs, '-^b', 'LineWidth', 1.5)
hold on
plot(n_values, avg_lbfgs(:,1), '-or', 'LineWidth', 1.5)
plot(n_values, avg_lbfgs(:,2), '-og', 'LineWidth', 1.5)
plot(n_values, avg_lbfgs(:,3), '-om', 'LineWidth', 1.5)

xlabel('Number of Variables (n)')
ylabel('Average Time per Iteration (ms)')
title('Average Iteration Time vs. Number of Variables')
legend('BFGS', 'L-BFGS (m=3)', 'L-BFGS (m=5)','L-BFGS (m=10)', 'Location', 'best')
grid on

% Figure 3: Total computational time
figure
plot(n_values, time_bfgs, '-^b', 'LineWidth', 1.5)
hold on
plot(n_values, time_lbfgs(:,1), '-or', 'LineWidth', 1.5)
plot(n_values, time_lbfgs(:,2), '-og', 'LineWidth', 1.5)
plot(n_values, time_lbfgs(:,3), '-om', 'LineWidth', 1.5)

xlabel('Number of Variables (n)')
ylabel('Total Computational Time (seconds)')
title('Total Computational Time vs. Number of Variables')
legend('BFGS', 'L-BFGS (m=3)', 'L-BFGS (m=5)','L-BFGS (m=10)', 'Location', 'best')
grid on

% Figure 4: Total computational time for L-BFGS only
figure
plot(n_values, time_lbfgs(:,1), '-or', 'LineWidth', 1.5)
hold on
plot(n_values, time_lbfgs(:,2), '-og', 'LineWidth', 1.5)
plot(n_values, time_lbfgs(:,3), '-om', 'LineWidth', 1.5)

xlabel('Number of Variables (n)')
ylabel('Total Computational Time (seconds)')
title('Effect of Memory Size on L-BFGS Performance')
legend('m=3', 'm=5', 'm=10', 'Location', 'best')
grid on