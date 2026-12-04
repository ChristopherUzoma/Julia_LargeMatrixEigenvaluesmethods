rand('seed', 0);
nn = 800;
A = gallery('wathen', nn, nn);
save("wathen.mat", "A", "-v7");