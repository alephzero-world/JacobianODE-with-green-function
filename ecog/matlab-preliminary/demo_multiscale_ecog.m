%% Demo: compare original and CAR for a single target ECoG channel.
% Requires MultiscaleECoGAnalyzer.m in the current folder / MATLAB path.
clear; close all; clc;
rng(7);
fs = 1000;
duration = 120;                 % seconds
N = fs * duration;
nChannels = 128;
t = (0:N-1)'/fs;
target = 17;

% Synthetic recording (samples x channels): baseline low-amplitude noise.
X = 0.35 * randn(N,nChannels,'single');
% Shared 43 Hz contamination that CAR should largely suppress.
common = single(0.45*sin(2*pi*43*t));
X = X + common;
% 55-80 s: coexisting 2, 11 and 78 Hz components in selected channel.
% Taper reduces spurious transients at onset and offset.
active = (t>=55 & t<=80);
env = zeros(N,1);
env(active) = sin(pi*(t(active)-55)/25).^2;
X(:,target) = X(:,target) + single(env.*( ...
    1.5*sin(2*pi*2*t) + 1.0*sin(2*pi*11*t) + ...
    0.8*sin(2*pi*78*t)));

an = MultiscaleECoGAnalyzer(fs,target);
an.GoodChannels = setdiff(1:nChannels,[9 24]); % example bad channels
an.Percentile = 95;
an.SmoothSec = 20;
an.HopSec = 0.25;
an.WindowSec = [4 2 0.5];
an.BaselineIntervals = [5 45; 90 115];
% CAUTION: synthetic data already lacks line noise; for real data, perform
% explicit notch / artifact QC BEFORE this class. No filtering done here.

R = an.compute(X);
an.plotSummary(R);

% Rank time points using smoothed score (overlapping windows).
[~,iO] = max(R.original.Mbar);
[~,iC] = max(R.CAR.Mbar);
fprintf('Original peak Mbar = %.2f at t = %.2f s\n', ...
    R.original.Mbar(iO), R.t(iO));
fprintf('CAR      peak Mbar = %.2f at t = %.2f s\n', ...
    R.CAR.Mbar(iC), R.t(iC));
fprintf('At CAR peak: C = %d, M = %.2f, Mbar = %.2f\n', ...
    R.CAR.C(iC), R.CAR.M(iC), R.CAR.Mbar(iC));

% Interactive OOP parameter adjustment from MATLAB command window:
an.Percentile = 97.5;  % stricter activity threshold
an.SmoothSec = 10;     % shorter temporal averaging
R2 = an.compute(X);    % original X remains unmodified
an.plotSummary(R2);

% On real ECoG data, replace synthetic generation by something like:
% load('ecog.mat','X');  % X must be [time samples x 128 channels]
% an = MultiscaleECoGAnalyzer(1000,17);
% an.GoodChannels = ...;          % based on prior QC
% an.BaselineIntervals = ...;     % clean baseline interval(s), in seconds
% R = an.compute(X);
% an.plotSummary(R);
