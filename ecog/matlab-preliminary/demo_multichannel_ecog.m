%% Demo: multi-channel ECoG screening -> ACF/coherence -> optional PCA-VAR
% Add MultiChannelECoGAnalyzer.m to the MATLAB path. Signal Processing Toolbox.
clear; close all; clc;
rng(11);
fs=1000; Nch=128; duration=90;
t=(0:fs*duration-1)'/fs;

% 128 synchronized channels. This is synthetic EXAMPLE data only.
X=single(0.32*randn(numel(t),Nch));
X=X+single(0.30*sin(2*pi*43*t));  % common component removable by CAR
% Two channel groups express multiband activity during 38-66 s.
env=zeros(size(t)); mask=t>=38 & t<=66;
env(mask)=sin(pi*(t(mask)-38)/28).^2;
for c=[12 17 19 24 32 34]
    phase=0.03*c;
    X(:,c)=X(:,c)+single(env.*(1.7*sin(2*pi*2.3*t+phase) + ...
        1.2*sin(2*pi*10*t+phase)+0.85*sin(2*pi*72*t+phase)));
end
for c=[47 49 52]
    X(:,c)=X(:,c)+single(env.*(0.9*sin(2*pi*5*t+0.2*c)+ ...
        0.8*sin(2*pi*35*t+0.2*c)));
end

an=MultiChannelECoGAnalyzer(fs);
an.GoodChannels=setdiff(1:Nch,[9 88]);
an.Percentile=95;
an.SmoothSec=20;
an.HopSec=0.5;       % for speed in demo; 0.25 is fine for real data
an.WindowSec=[4 2 0.5];
an.BaselineIntervals=[5 30; 72 84];
an.ScoreReference='CAR';
an.ACFMaxLagSec=4;

R=an.compute(X);   % both original and CAR
an.plotOverview(R,'original');
an.plotOverview(R,'CAR');

interval=[38 66];
Tcar=an.rankChannels(R,'CAR',interval);
Torig=an.rankChannels(R,'original',interval);
disp('CAR top channels:');disp(Tcar(1:10,:));
disp('Original top channels:');disp(Torig(1:10,:));

% Greedy selection: rank by Mbar but avoid pairs with abs(r)>=0.85.
chosen=an.selectComplementary(X,R,interval,6,'CAR',0.85);
fprintf('Chosen channels: %s\n',mat2str(chosen));
Acar=an.analyzeInterval(X,R,interval,chosen,'CAR');
Aoriginal=an.analyzeInterval(X,R,interval,chosen,'original');
an.plotInterval(Acar);
an.plotInterval(Aoriginal);

% Exploratory local linear model for low-passed PCA state only (not a
% ground-truth Jacobian, and does NOT include >40 Hz activity).
L=an.fitLocalLinear(X,R,interval,chosen,'CAR');
fprintf('Local PCA-VAR: PCs=%d, 1-step R2=%.3f\n',L.PCs,L.oneStepR2);
disp('Estimated continuous-time eigenvalues [1/s]:');
disp(L.continuousEigenvalues);

% Parameter changes (handle object):
% an.Percentile=97.5; an.SmoothSec=10; R2=an.compute(X);
%
% Real data usage:
% load('ECoG_128ch.mat','X'); % X must be synchronized samples x channels
% an=MultiChannelECoGAnalyzer(1000);
% an.GoodChannels=...;       % QC first
% an.BaselineIntervals=...;   % artifact-free baseline intervals
% R=an.compute(X);
% an.plotOverview(R,'CAR');
% ranking=an.rankChannels(R,'CAR',[120 140]);
% chosen=ranking.Channel(1:6)';
% A=an.analyzeInterval(X,R,[120 140],chosen,'CAR');
% an.plotInterval(A);
