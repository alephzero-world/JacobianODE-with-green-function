%% Demo: compare raw/envelope ACF decay times for selected ECoG channels/IOIs
% Prerequisites: X, N (= multichannel compute result), an already in workspace.
% For example:
%   load('ECoG_128ch.mat','X');
%   an = MultiChannelECoGAnalyzer(1000);
%   an.GoodChannels = ...;
%   N = an.compute(X);             % only if N has not been computed yet
%
% Use your actual selected IOI coordinates; these are examples only.
channels  = [60 125 61 52 39];
intervals = [1500 1525; 2300 2325; 2880 2905];
reference = 'CAR';                  % or 'original'

opts = struct();
opts.MaxLagSec    = 5;             % ACF time axis, seconds
opts.ACFSmoothSec = 0.05;          % smooth envelope ACF for crossing detection
opts.HoldBelowSec = 0.1;           % avoid isolated threshold crossings
opts.MakePlots    = true;

[S, tauTable] = compareECoGACFTimescales( ...
    X, N, an, channels, intervals, reference, opts);

disp(tauTable(1:min(25,height(tauTable)),:));
% Tables: one row per (IOI, channel, raw or envelope band)
writetable(tauTable,'acf_decay_timescales.csv');

% Direct access to estimated timescales:
% S.rawTau      : [nChannels x nIOI] (first 1/e decorrelation)
% S.envelopeTau : [nChannels x nBands x nIOI]
% S.rawACF      : [lag x nChannels x nIOI]
% S.envelopeACF : [lag x nChannels x nBands x nIOI]
%
% Example: channel 60 (1st), 1st IOI, delta (1st band):
% plot(S.lagSec, S.envelopeACF(:,1,1,1));
% fprintf('Delta envelope tau: %.3f s\n', S.envelopeTau(1,1,1));
