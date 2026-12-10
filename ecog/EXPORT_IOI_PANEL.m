function E = EXPORT_IOI_PANEL(projectDir, outputRoot, seed)
% EXPORT_IOI_PANEL Build 18 artifact-free 2-s intervals from IOI rankings.
% The six highest-ranked 25-s IOI windows each contribute three mutually
% non-overlapping intervals. Artifact exclusion uses any Q.autoReject flag in
% the selected 16 channels OR Q.windowTable.ManualReject, expanded by 0.5 s.

if nargin<1 || isempty(projectDir)
    projectDir='C:/Users/egoni/OneDrive/Desktop/Classes/2026-2/Applied mathematics theory/Project';
end
if nargin<2 || isempty(outputRoot)
    outputRoot=fullfile(fileparts(mfilename('fullpath')),'data','IOI_2s_Panel_seed20261129');
end
if nargin<3 || isempty(seed), seed=20261129; end

fs=1000; durationSec=2; guardSec=0.5; perSource=3;
assert(~isfolder(outputRoot),'OutputRoot exists; refusing to overwrite: %s',outputRoot);
I=load(fullfile(projectDir,'IOI_1106.mat'),'selected');
R=load(fullfile(projectDir,'ranking_IOI1.mat'),'ranking');
Qfile=fullfile(projectDir,'Figure','QC_20261124_164021','QC_results.mat');
S=load(Qfile,'Q'); Q=S.Q;
assert(height(I.selected)>=6 && height(R.ranking)>=16,'Ranking files are incomplete.');
sources=I.selected(1:6,:); channels=double(R.ranking.Channel(1:16))';
assert(all(abs((sources.End-sources.Start)-25)<1e-9),'Top IOI windows must be 25 s.');
assert(numel(unique(channels))==16 && all(channels>=1 & channels<=128),'Invalid channels.');
assert(Q.cfg.Fs==fs && size(Q.autoReject,2)>=max(channels),'QC sampling/channel mismatch.');

reject=any(Q.autoReject(:,channels),2) | Q.windowTable.ManualReject;
artifactStart=max(0,double(Q.windowTable.StartSec(reject))-guardSec);
artifactEnd=double(Q.windowTable.EndSec(reject))+guardSec;

dataFile=fullfile(projectDir,'ECoG_128ch_session1.mat');
m=matfile(dataFile); sz=size(m,'X');
assert(sz(1)>=round(max(sources.End)*fs) && sz(2)>=max(channels),'ECoG dimensions mismatch.');
mkdir(outputRoot); mkdir(fullfile(outputRoot,'IOI')); rng(seed,'twister');

manifest=table; chosen=zeros(0,2); intervalIndex=0;
for sourceRank=1:6
    sourceStart=double(sources.Start(sourceRank)); sourceEnd=double(sources.End(sourceRank));
    candidates=(round(sourceStart*1000):round((sourceEnd-durationSec)*1000))'/1000;
    clean=true(size(candidates));
    for a=1:numel(artifactStart)
        clean=clean & ~(candidates < artifactEnd(a) & candidates+durationSec > artifactStart(a));
    end
    candidates=candidates(clean); order=randperm(numel(candidates)); selected=zeros(0,1);
    for k=order
        startSec=candidates(k);
        if all(startSec+durationSec<=selected | startSec>=selected+durationSec)
            selected(end+1,1)=startSec; %#ok<AGROW>
            if numel(selected)==perSource, break; end
        end
    end
    assert(numel(selected)==perSource,'Source rank %d lacks three clean non-overlapping intervals.',sourceRank);
    selected=sort(selected);
    for withinSource=1:perSource
        intervalIndex=intervalIndex+1; startSec=selected(withinSource); endSec=startSec+durationSec;
        startSample=round(startSec*fs)+1; endSample=round(endSec*fs);
        X_epoch=zeros(16,durationSec*fs,'double');
        for c=1:16, X_epoch(c,:)=double(m.X(startSample:endSample,channels(c)))'; end
        assert(isequal(size(X_epoch),[16 2000]) && all(isfinite(X_epoch),'all'),'Invalid extraction.');
        originalChannels=channels; sourceIOIRank=sourceRank; sourceStartSec=sourceStart; sourceEndSec=sourceEnd;
        epochIndex=1; startMs=round(startSec*1000); endMsExclusive=round(endSec*1000);
        filename=sprintf('H1_IOI_interval%02d_epoch01.mat',intervalIndex);
        save(fullfile(outputRoot,'IOI',filename),'X_epoch','fs','originalChannels', ...
            'intervalIndex','epochIndex','startSec','endSec','startMs','endMsExclusive', ...
            'startSample','endSample','sourceIOIRank','sourceStartSec','sourceEndSec','seed','-v7.3');
        row=table(intervalIndex,sourceRank,withinSource,sourceStart,sourceEnd,startSec,endSec, ...
            startSample,endSample,string(filename),'VariableNames',{'IntervalIndex','SourceIOIRank', ...
            'WithinSourceIndex','SourceStartSec','SourceEndSec','StartSec','EndSec', ...
            'StartSample1Based','EndSample1Based','FileName'});
        manifest=[manifest;row]; %#ok<AGROW>
        chosen(end+1,:)=[startSec endSec]; %#ok<AGROW>
    end
end

assert(height(manifest)==18 && all(diff(sortrows(chosen,1),1,2)>0),'Expected 18 valid intervals.');
writetable(manifest,fullfile(outputRoot,'IOI_panel_manifest.csv'));
writetable(sources,fullfile(outputRoot,'source_IOI_top6.csv'));
writetable(R.ranking(1:16,:),fullfile(outputRoot,'channel_ranking_top16.csv'));
provenance=struct('seed',seed,'fs',fs,'durationSec',durationSec,'artifactGuardSec',guardSec, ...
    'artifactDefinition','any selected-channel Q.autoReject OR ManualReject','qcFile',Qfile, ...
    'sourceIOIFile',fullfile(projectDir,'IOI_1106.mat'),'rankingFile',fullfile(projectDir,'ranking_IOI1.mat'));
save(fullfile(outputRoot,'IOI_panel_summary.mat'),'manifest','sources','channels','provenance','-v7.3');
E=struct('outputRoot',outputRoot,'manifest',manifest,'channels',channels,'provenance',provenance);
fprintf('Exported %d intervals to %s\n',height(manifest),outputRoot);
end
