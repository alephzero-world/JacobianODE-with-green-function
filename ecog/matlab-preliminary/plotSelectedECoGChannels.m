function stats = plotSelectedECoGChannels(N, channels, interval, reference)
% plotSelectedECoGChannels Compare band powers, active bands, C/M/Mbar.
%   stats = plotSelectedECoGChannels(N,[60 125 61 52 39],[1500 1525],'CAR');
% INPUTS
%   N         : output of MultiChannelECoGAnalyzer.compute(X)
%   channels  : original channel IDs (not good-channel indices)
%   interval  : [start end] in seconds
%   reference : 'CAR' (default) or 'original'
% OUTPUT
%   stats : summary table for the chosen interval
%
% The plotted relative log-power = log10(P) - baseline 95%-ile threshold
% (or whichever percentile was used in N.settings.Percentile).
% Therefore >0 means active. It is NOT an aperiodic-corrected power.

if nargin < 4 || isempty(reference), reference = 'CAR'; end
assert(isstruct(N) && isfield(N,'t') && isfield(N,'goodChannels'), ...
    'N must be a multichannel result struct.');
assert(isnumeric(channels) && isvector(channels) && ~isempty(channels), ...
    'channels must be a nonempty vector of original channel IDs.');
channels = unique(channels(:).','stable');
assert(numel(interval)==2 && interval(2)>interval(1), ...
    'interval must be [start_s end_s].');
assert(all(ismember(channels,N.goodChannels)), ...
    'One or more requested channels are not in N.goodChannels.');

switch lower(char(reference))
    case 'car', S = N.CAR; reference = 'CAR';
    case 'original', S = N.original; reference = 'original';
    otherwise, error('reference must be CAR or original.');
end

[~,pos] = ismember(channels,N.goodChannels);
t = N.t(:);
use = (t >= interval(1) & t <= interval(2));
assert(nnz(use)>1,'No time bins inside interval.');
tI = t(use);

nC = numel(channels);
nB = size(S.logPower,2);
if isfield(N,'settings') && isfield(N.settings,'BandNames')
    bandNames = cellstr(string(N.settings.BandNames));
else
    bandNames = {'delta','theta','alpha','beta','low gamma','high gamma'};
end
if numel(bandNames)~=nB
    bandNames = arrayfun(@(x)sprintf('Band %d',x),1:nB,'UniformOutput',false);
end

% [time x band x selected channels]
LP = double(S.logPower(use,:,pos));
TH = double(S.threshold(:,pos)); % [band x selected channels]
rel = LP - reshape(TH,[1,nB,nC]);
ACT = logical(S.active(use,:,pos));
C = double(S.C(use,pos));
M = double(S.M(use,pos));
Mbar = double(S.Mbar(use,pos));

% Consistent color limits across all channels for comparability.
finiteRel = rel(isfinite(rel));
assert(~isempty(finiteRel),'No finite band power.');
sortedAbs = sort(abs(finiteRel(:)));
idx98 = max(1,ceil(0.98*numel(sortedAbs)));
lim = max(0.1,sortedAbs(idx98));

% Figure 1: one row per channel; columns: band power, M/Mbar, C.
f1 = figure('Color','w','Name','Selected channels: band power and multiscale scores', ...
    'Position',[70 80 1500 max(440,225*nC)]);
tl = tiledlayout(nC,3,'TileSpacing','compact','Padding','compact');
for k=1:nC
    ax=nexttile(tl,(k-1)*3+1);
    imagesc(ax,tI,1:nB,rel(:,:,k).');
    axis(ax,'xy');
    clim(ax,[-lim lim]);
    colormap(ax,parula);
    yticks(ax,1:nB); yticklabels(ax,bandNames);
    ylabel(ax,sprintf('Ch %d | Band',channels(k)));
    xlim(ax,interval);
    title(ax,'log_{10} power - activation threshold');
    if k==nC, xlabel(ax,'Time (s)'); end
    cb=colorbar(ax); cb.Label.String='log_{10} power excess';

    ax=nexttile(tl,(k-1)*3+2);
    plot(ax,tI,M(:,k),'Color',[.7 .7 .7],'LineWidth',.8); hold(ax,'on');
    plot(ax,tI,Mbar(:,k),'Color',[.1 .35 .8],'LineWidth',1.8); hold(ax,'off');
    xlim(ax,interval); ylim(ax,[0 max(1,max([M(:);Mbar(:)])*1.05)]);
    grid(ax,'on');
    title(ax,'M(t) (gray), Mbar(t) (blue)');
    if k==nC, xlabel(ax,'Time (s)'); end
    ylabel(ax,'Score');

    ax=nexttile(tl,(k-1)*3+3);
    stairs(ax,tI,C(:,k),'Color',[.8 .3 .2],'LineWidth',1.25);
    xlim(ax,interval); ylim(ax,[-.2 nB+.3]); yticks(ax,0:nB);
    grid(ax,'on');
    title(ax,'C(t): active band count');
    ylabel(ax,'Count');
    if k==nC, xlabel(ax,'Time (s)'); end
end
sgtitle(tl,sprintf('%s | %.2f–%.2f s | Selected channels: %s', ...
    reference,interval(1),interval(2),num2str(channels)));

% Figure 2: direct channel-by-channel comparisons.
f2 = figure('Color','w','Name','Selected channels: cross-channel summary', ...
    'Position',[110 90 1400 760]);
tl2=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl2,1);
imagesc(ax,tI,1:nC,Mbar.'); axis(ax,'xy'); colorbar(ax);
yticks(ax,1:nC); yticklabels(ax,string(channels));
xlabel(ax,'Time (s)');ylabel(ax,'Channel');title(ax,'Mbar(t)');
ax=nexttile(tl2,2);
imagesc(ax,tI,1:nC,C.');axis(ax,'xy'); colorbar(ax);clim(ax,[0 nB]);
yticks(ax,1:nC);yticklabels(ax,string(channels));
xlabel(ax,'Time (s)');ylabel(ax,'Channel');title(ax,'C(t)');
ax=nexttile(tl2,3);
duty = squeeze(mean(ACT,1)); % [band x channel]
if nC==1, duty=reshape(duty,[nB 1]);end
imagesc(ax,1:nB,1:nC,duty.');axis(ax,'xy');colorbar(ax);clim(ax,[0 1]);
xticks(ax,1:nB);xticklabels(ax,bandNames);xtickangle(ax,25);
yticks(ax,1:nC);yticklabels(ax,string(channels));
ylabel(ax,'Channel');title(ax,'Band activation fraction in interval');
ax=nexttile(tl2,4);
plot(ax,tI,Mbar,'LineWidth',1.5);grid(ax,'on');xlim(ax,interval);
xlabel(ax,'Time (s)');ylabel(ax,'Mbar(t)');title(ax,'Mbar(t) overlay');
legend(ax,compose('Ch %d',channels),'Location','best');
sgtitle(tl2,sprintf('%s: channel comparison in %.2f–%.2f s', ...
    reference,interval(1),interval(2)));

meanMbar = mean(Mbar,1).';
meanM = mean(M,1).';
meanC = mean(C,1).';
dutyC2 = mean(C>=2,1).';
maxMbar = max(Mbar,[],1).';
stats = table(channels(:),meanMbar,meanM,meanC,dutyC2,maxMbar, ...
    'VariableNames',{'Channel','MeanMbar','MeanM','MeanC','DutyCge2','PeakMbar'});
fprintf('\n%s | selected interval [%.2f %.2f] seconds:\n',reference,interval(1),interval(2));
disp(stats);
end
