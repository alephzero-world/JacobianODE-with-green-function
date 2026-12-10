%% Macaque ECoG-only sleep staging (temporary spectral labels)
% REQUIREMENTS: X [samples x 128], Fs=1000.
% Load your existing data first, e.g.:
% load('ECoG_128ch.mat','X');
assert(exist('X','var')==1,'Load X [time x channels] first.');

stager = MacaqueECoGSleepStager(1000);
stager.EpochSec = 10;          % 10 seconds; also try 20 or 30
stager.Reference = 'original'; % 'original' or 'CAR'
stager.NumStates = 3;          % provisional Wake/NREM/REM-like

% IMPORTANT: provide only channels that passed QC.
% You may reuse N.goodChannels from MultiChannelECoGAnalyzer.
if exist('N','var') == 1 && isfield(N,'goodChannels')
    stager.GoodChannels = N.goodChannels;
else
    stager.GoodChannels = 1:size(X,2);
end

% Use spatially distributed, QC-passed staging contacts.
% [] = ALL good channels; for speed first use ~8-16 representative contacts.
% Example candidates; replace with your own QC-passed contacts.
exampleContacts = [60 125 61 52 39];
exampleContacts = intersect(exampleContacts,stager.GoodChannels,'stable');
if isempty(exampleContacts)
    stager.StageChannels = stager.GoodChannels;
else
    stager.StageChannels = exampleContacts;
end

% Optional: manually exclude artifact intervals verified by raw inspection.
% This is NOT the clean baseline list used by N's percentile threshold.
stager.ExcludeIntervals = [];
stager.ArtifactZ = 10;        % robust z-score units, NOT 10 dB RMS
stager.ArtifactMinSamples = 5;
stager.MinClusterMargin = 0.05;
stager.MinBoutSec = 20;

% Compute the 3-state exploratory result.
Sleep = stager.compute(X);
stager.plotOverview(Sleep);
stager.plotClusters(Sleep);
disp(Sleep.epochTable(1:min(12,height(Sleep.epochTable)),:));

% Compare with the original rat-inspired binary classification.
stager.NumStates = 2;
SleepBinary = stager.compute(X);
stager.plotOverview(SleepBinary);

% Summarize preselected 25-second IOIs WITHOUT rerunning kmeans.
IOIs = [1500 1525; 2300 2325; 2880 2905]; % REPLACE with actual IOIs
IOISummary = stager.summarizeIOIs(Sleep,IOIs);
disp(IOISummary);

% Export compact results (do not duplicate raw X).
save('MacaqueSleepStagingResults.mat','Sleep','SleepBinary','IOISummary','-v7.3');
writetable(Sleep.epochTable,'MacaqueSleepStagingEpochs.csv');
writetable(IOISummary,'MacaqueSleepIOISummary.csv');

% Optional sample-wise codes: 0=unknown, 1=wake-like,
% 2=NREM-like (3-state) or sleep-like (2-state), 3=REM-like.
% sleepSampleLabels = stager.expandToSamples(Sleep,size(X,1));
