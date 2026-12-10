clear; clc;
chibi = 'E:\raw_data\C\SLP\M20120705SLP_Anesthesia+and+Sleep_Chibi_Toru+Yanagawa_mat_ECoG128\Session1';

fs = 1000;
%%
X = [];
for ch = 1:128
    filename = fullfile(chibi, sprintf("ECoG_ch%d", ch));
    S = load(filename);
    vars = fieldnames(S); 
    x = S.(vars{1}); x = double(x(:));
    
    if ch == 1
        N = numel(x);
        X = zeros(N, 128);
    else
        assert(numel(x) == N, 'Sample length mismatch');
    end

    X(:, ch) = x;
end

size(X)

%%
save('ECoG_128ch_session1', 'X', '-v7.3');
%%
single_channel_result = cell(128, 1);

for target = 1:128
    an = MultiscaleECoGAnalyzer(fs, target);
    an.GoodChannels = setdiff(1:128, [9, 24]);
    an.Percentile = 95;
    an.SmoothSec = 20;
    an.HopSec = 0.25;
    an.BaselineIntervals = [10 50; 100 140];
    R = an.compute(X);
    single_channel_result{target} = R;
    fprintf('target %d is done\n', target);
end

%% Baseline
if size(X,2) ~= 128 && size(X,1) == 128
    X = X.';
end

[nSamples, nChannels] = size(X);
nWindows = floor(nSamples / fs); 
rmsMap = nan(nChannels, nWindows);
for c = 1:nChannels
    x = double(X(1:nWindows*fs, c));
    x = reshape(x, fs, nWindows);
    rmsMap(c,:) = sqrt(mean(x.^2, 1, 'omitnan'));
end
tRMS = (0:nWindows - 1) + 0.5;
baselineRMS = median(rmsMap, 2, 'omitnan');
relativeRMS = 20*log10(max(rmsMap, eps) ./ max(baselineRMS, eps));
figure('Color','w','Position',[100 100 1100 650]);

tiledlayout(2,1,'TileSpacing','compact');

nexttile;
imagesc(tRMS, 1:nChannels, rmsMap);
axis xy;
colorbar;
xlabel('Time (s)');
ylabel('Channel');
title('Absolute RMS (1-second windows)');

nexttile;
imagesc(tRMS, 1:nChannels, relativeRMS);
axis xy;
colorbar;
clim([-12 12]);
xlabel('Time (s)');
ylabel('Channel');
title('Relative RMS (dB from channel median)');
colormap(turbo);

%% Automatic thresholding
rmsThresholdDB = 10;
highRMS = relativeRMS > rmsThresholdDB;
nHighChannels =sum(highRMS, 1);

figure('Color','w');
plot(tRMS, nHighChannels, 'k');
xlabel('Time (s)');
ylabel('Number of high-RMS channels');
title('Simultaneous high-amplitude events');
grid on;

% Example: at least 20 channels exceed the threshold
candidateTimes = tRMS(nHighChannels >= 20);



%% Artifact inspection: raw + R power + spectrogram
channelInspect = 60;
intervalInspect = [212 237];

% R must belong to the selected channel.

idx = round(intervalInspect * fs) + 1;
idx(1) = max(idx(1), 1);
idx(2) = min(idx(2), size(X,1));

x = double(X(idx(1):idx(2), channelInspect));
t = ((idx(1):idx(2)) - 1)' / fs;

% Existing result
maskR = R.t >= intervalInspect(1) & R.t <= intervalInspect(2);
P = R.original.power(maskR,:);

% Local STFT
w = round(2*fs);
ov = round(0.9*w);
nfft = 4096;

[~,F,Ts,PSD] = spectrogram( ...
    x, hann(w), ov, nfft, fs);

Ts = Ts + t(1);
fmask = F >= 1 & F <= 120;

% Plot
figure('Color','w','Position',[80 80 1200 850]);
tiledlayout(3,1,'TileSpacing','compact');

nexttile;
plot(t, x, 'k');
xlim(intervalInspect);
ylabel('Amplitude');
title(sprintf('Ch %d: Raw trace', channelInspect));
grid on;

nexttile;
imagesc(R.t(maskR), 1:6, P.');
axis xy;
yticks(1:6);
yticklabels({'Delta','Theta','Alpha', ...
             'Beta','Low gamma','High gamma'});
xlim(intervalInspect);
ylabel('Band');
title('Precomputed band power (R.original)');
colorbar;

nexttile;
imagesc(Ts, F(fmask), ...
    10*log10(max(PSD(fmask,:),eps)));
axis xy;
xlim(intervalInspect);
ylim([1 120]);
xlabel('Time (s)');
ylabel('Frequency (Hz)');
title('Detailed spectrogram');
colorbar;

colormap(turbo);


%% Multichannel
% smoothSec: Mbar integral window, t-T/2:t+T/2
% HopSec: time bin in the spectrogram 
% WindowSec: spectral window
% BaselineIntervals: 
% ACFMaxLagSec: Autocorrelation time lag tau

mn = MultiChannelECoGAnalyzer(fs);
mn.GoodChannels=1:128;
mn.Percentile=95;
mn.SmoothSec=10;
mn.HopSec=0.25;       
mn.WindowSec=[4 2 0.5];
% 4/2/0.5 seconds window (for low, mid, high freq each), shifting it by 0.25sec
mn.BaselineIntervals=[50 140; 240 265; 270 290; 320 380; 700 725; 2300 2350; 2400 2450; 2880 2990];
mn.ScoreReference='CAR';
mn.ACFMaxLagSec=4;
N = mn.compute(X);

%%
mn.plotOverview(N, 'original');
mn.plotOverview(N, 'CAR');
%% Interest of interval selection
intervalSec = 25; stepSec = 5;
t = N.t(:); 
Mbar = N.CAR.Mbar;
C = N.CAR.C;
if size(Mbar, 1) ~= numel(t)
    Mbar = Mbar.';
end
if size(C,1) ~= numel(t)
    C = C.';
end
G = mean(Mbar, 2, 'omitnan'); % Across-channel mean Mbar 

highThr = nan(1, nChannels);
for c = 1:nChannels
    v = Mbar(:, c);
    v = v(isfinite(v) & v>0);
    if ~isempty(v)
        highThr(c) = prctile(v, 80); %channel 별 Mbar의 80% percentile 
    end
end

starts = t(1):stepSec:(t(end)-intervalSec);
nWin = numel(starts);
meanG = nan(nWin, 1);
coverage = nan(nWin, 1);
duty = nan(nWin, 1);
meanC = nan(nWin, 1);

for k = 1:nWin
    idx = t >= starts(k) & t < starts(k) + intervalSec;
    meanG(k) = mean(G(idx), 'omitnan');
    highActivity = Mbar(idx, :) >= highThr;
    coverage(k) = mean(any(highActivity, 1)); % 1번이라도 high Mbar 기준 넘은 채널의 비율 
    duty(k) = mean(C(idx, :) >= 2, 'all');
    meanC(k) = mean(C(idx, :), 'all', 'omitnan');
end

candidateTable = table( ...
    starts(:), starts(:)+intervalSec, ...
    meanG, coverage, duty, meanC, ...
    'VariableNames', ...
    {'Start','End','MeanG','Coverage','Duty','MeanC'});

% Initial ranking: aggregate score
candidateTable = sortrows( ...
    candidateTable,'MeanG','descend');

disp(candidateTable(1:20,:));
%% unique
nSelect = 10;
selected = candidateTable([], :);
for k = 1:height(candidateTable)
    s = candidateTable.Start(k);
    e = candidateTable.End(k);
    if isempty(selected)
        keep = true;
    else
        keep = all(e<=selected.Start | s>= selected.End);
    end
    if keep
        selected = [selected; candidateTable(k, :)];
    end
    if height(selected) >= nSelect
        break;
    end
end
disp(selected);

%% Interval of Interest
nIOI = 3;
tIOI = nan(nIOI,2); % total interval of interest 
tIOI(:, 1) = selected.Start(1:nIOI); 
tIOI(:, 2) = selected.End(1:nIOI);

%% Ranking
IOI = tIOI(1,:);
ranking = mn.rankChannels(N, 'CAR', IOI);
disp(ranking(1:10, :));

channels = mn.selectComplementary(X, N, IOI, 6, 'CAR', 0.85); 
A = mn.analyzeInterval(X, N, IOI, channels, 'CAR');
mn.plotInterval(A);

%% PSD, M, Mbar ,C, Band activation fraction of candidate channels
stats = plotSelectedECoGChannels(N, ranking.Channel(1:5)', IOI, 'CAR');
%% Envlope ACF of candidate channels
opts.MaxLagSec = 5;
opts.ACFSmoothSec = 0.05;
opts.HoldBelowSec = 0.1;
opts.MakePlots = true;
[S, tauTable] = compareECoGACFTimescales(X, N, mn, channels, tIOI, 'CAR', opts);
%% Tau 
tauTable_theta_1 = tauTable(tauTable.StartSec == 212 & strcmpi(string(tauTable.Signal), 'theta'), :);

%% Sleep staging
stager = MacaqueECoGSleepStager(fs);
stager.GoodChannels = 1:128;
stager.StageChannels = channels;
stager.EpochSec = 10;
stager.NumStates = 3;
stager.Reference = 'CAR';

Sleep = stager.compute(X);
stager.plotOverview(Sleep);
stager.plotClusters(Sleep);

%% Which stage
wIOI = [selected.Start selected.End];
IOISummary = stager.summarizeIOIs(Sleep, wIOI);

disp(IOISummary);
