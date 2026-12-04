% Plot the solution x with the discretization info in datafile
function plot_heatsink(x,datafile)
data = load(datafile);
K         = data.K;          % full stiffness
F0        = data.F;          % base "load vector"
coords    = data.coords;     % node coordinates N x 3
tri       = data.tri;        % triangulation M x 3
baseNodes = data.baseNodes;  % indices of base nodes 
topNodes  = data.topNodes;   % indices of top nodes  

N = size(coords,1);

%% --- Parameters for Gaussian base temperature ---

Tinf    = 293.15;   % K, ambient
T0      = 363.15;   % K, peak at center (e.g. 90°C)
sigma   = 0.03;     % m, Gaussian width
x_center = 0.0;     % m
z_center = 0.0;     % m


% Extract base node positions
x_base = coords(baseNodes,1);
z_base = coords(baseNodes,3);

% Here is the distribution. Not so important for plotting of solution 
dx2 = (x_base - x_center).^2;
dz2 = (z_base - z_center).^2;
Tbase = Tinf + (T0 - Tinf) .* exp(-(dx2 + dz2) / (2*sigma^2));

% Initialize full temperature vector with ambient
T = Tinf * ones(N,1);
T(baseNodes) = Tbase;

fixed = false(N,1);
fixed(baseNodes) = true;
free  = ~fixed;
T(free) = x;

clf;
trisurf(tri, coords(:,1), coords(:,2), coords(:,3), T, ...
        'FaceColor','interp','EdgeColor','none');
axis equal;
xlabel('x [m]'); ylabel('y [m]'); zlabel('z [m]');
title('Steady-state temperature');
colorbar;
camlight headlight; 
% lighting gouraud;


end