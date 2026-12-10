classdef MacaqueECoGSleepStager < handle
    % MacaqueECoGSleepStager
    % Exploratory ECoG-only power-based sleep-state screening.
    % Adapted from uploaded sleep_classification2.m (rat; Welch + kmeans).
    % Input: X [samples x channels], Fs = 1000 Hz by default.
    %
    % 2-state: Wake-like (1), Sleep-like (2), Unknown (0).
    % 3-state: Wake-like (1), NREM-like (2), REM-like (3), Unknown (0).
    % IMPORTANT: 3-state labels are hypotheses, NOT validated sleep scores.
    % EOG / EMG / behavior are needed for reliable wake-REM separation.
    %
    % Requires Signal Processing Toolbox (pwelch, hann) and
    % Statistics and Machine Learning Toolbox (kmeans).

    properties
        Fs = 1000
        EpochSec = 10                   % nonoverlapping spectral epochs
        Reference = 'original'          % 'original' or 'CAR'
        GoodChannels = []               % [] means all; used for CAR
        StageChannels = []              % [] means all good channels
        NumStates = 3                   % 2: faithful binary, 3: exploratory

        WelchWindowSec = 4              % spectral window within each epoch
        WelchOverlapFraction = 0.50
        Bands = [0.5 4; 4 8; 8 13; 12 16; 13 30; ...
                 30 55; 65 100; 40 70]
        BandNames = {'delta','theta','alpha','sigma', ...
                     'beta','lowGamma','highGamma','ratGamma'}
        TotalPowerRange = [0.5 100]

        ArtifactZ = 10                  % robust amplitude z threshold (NOT dB)
        ArtifactMinSamples = 5          % within ANY individual channel / epoch
        FlatlineFraction = 0.002        % std(epoch) / robust scale
        ExcludeIntervals = []           % manual [start_s end_s] rows
        CalibrationMaxSamples = 30000   % stratified across entire recording

        ClusterReplicates = 20
        RandomSeed = 42
        MinClusterMargin = 0.05         % ambiguous cluster -> Unknown
        MinBoutSec = 20                 % short isolated bouts -> Unknown
    end

    methods
        function obj = MacaqueECoGSleepStager(fs)
            if nargin >= 1 && ~isempty(fs), obj.Fs = fs; end
        end

        function S = compute(obj, X)
            obj.validateConfiguration(X);
            [nSamples,nCh] = size(X);
            good = obj.channelsOrAll(obj.GoodChannels,nCh);
            stageCh = obj.StageChannels;
            if isempty(stageCh), stageCh = good; end
            stageCh = unique(stageCh(:)','stable');
            assert(all(ismember(stageCh,good)), ...
                'StageChannels must belong to GoodChannels.');
            [tf,idxStage] = ismember(stageCh,good);
            assert(all(tf),'Invalid StageChannels.');

            ref = lower(char(obj.Reference));
            epochN = round(obj.EpochSec*obj.Fs);
            nEpoch = floor(nSamples/epochN);
            assert(nEpoch >= 8,'Recording is too short for current EpochSec.');
            startSec = (0:nEpoch-1)'*epochN/obj.Fs;
            endSec = (1:nEpoch)'*epochN/obj.Fs;
            midSec = (startSec+endSec)/2;
            nBands = size(obj.Bands,1);
            bandPower = nan(nEpoch,nBands);
            totalPower = nan(nEpoch,1);
            artifactEpoch = false(nEpoch,1);
            excludedEpoch = false(nEpoch,1);
            reason = repmat({''},nEpoch,1);

            % Robust calibration is performed on a sparse uniform sample,
            % not on a full copied 4,000-second x 128-ch double matrix.
            calibrationIndices = unique(round(linspace(1,nSamples, ...
                min(obj.CalibrationMaxSamples,nSamples))));
            if strcmp(ref,'car')
                calAll = double(X(calibrationIndices,good));
                calSignal = bsxfun(@minus,calAll(:,idxStage), ...
                    mean(calAll,2));
                clear calAll;
            else
                calSignal = double(X(calibrationIndices,stageCh));
            end
            center = median(calSignal,1,'omitnan');
            absDev = abs(bsxfun(@minus,calSignal,center));
            robustScale = 1.4826*median(absDev,1,'omitnan');
            fallbackScale = std(calSignal,0,1,'omitnan');
            invalidScale = ~isfinite(robustScale) | robustScale <= eps;
            robustScale(invalidScale) = fallbackScale(invalidScale);
            assert(all(isfinite(robustScale)) && all(robustScale>eps), ...
                'Flat/broken calibration channel. Change StageChannels.');
            clear calSignal absDev;

            % Welch parameter selection; no implicit padding of an epoch.
            welchN = min(epochN,round(obj.WelchWindowSec*obj.Fs));
            overlapN = floor(obj.WelchOverlapFraction*welchN);
            nfft = 2^nextpow2(welchN);
            win = hann(welchN,'periodic');

            for k = 1:nEpoch
                isExcluded = false;
                for j = 1:size(obj.ExcludeIntervals,1)
                    if startSec(k)<obj.ExcludeIntervals(j,2) && ...
                            endSec(k)>obj.ExcludeIntervals(j,1)
                        isExcluded = true; break;
                    end
                end
                if isExcluded
                    excludedEpoch(k) = true;
                    reason{k} = 'manual exclusion';
                    continue;
                end

                ix = (k-1)*epochN + (1:epochN);
                if strcmp(ref,'car')
                    segAll = double(X(ix,good));
                    if ~all(isfinite(segAll(:)))
                        artifactEpoch(k)=true; reason{k}='nonfinite CAR input';
                        continue;
                    end
                    Y = bsxfun(@minus,segAll(:,idxStage),mean(segAll,2));
                else
                    Y = double(X(ix,stageCh));
                end
                if ~all(isfinite(Y(:)))
                    artifactEpoch(k)=true; reason{k}='nonfinite stage channel';
                    continue;
                end

                Z = bsxfun(@rdivide,bsxfun(@minus,Y,center),robustScale);
                nExtreme = sum(abs(Z)>obj.ArtifactZ,1);
                flatline = std(Y,0,1)<obj.FlatlineFraction*robustScale;
                if any(nExtreme>=obj.ArtifactMinSamples) || any(flatline)
                    artifactEpoch(k)=true;
                    if any(nExtreme>=obj.ArtifactMinSamples)
                        reason{k}='high amplitude';
                    else
                        reason{k}='flatline';
                    end
                    continue;
                end

                % Channel normalization makes contact amplitudes comparable.
                % Average channel PSDs in LINEAR units (not waveforms) so
                % opposite-phase activity is not canceled by spatial mean.
                [P,F] = pwelch(Z,win,overlapN,nfft,obj.Fs);
                meanPSD = mean(P,2);
                for b = 1:nBands
                    use = (F>=obj.Bands(b,1)) & (F<=obj.Bands(b,2));
                    assert(nnz(use)>=2,'Band %d needs >=2 Welch bins.',b);
                    bandPower(k,b) = trapz(F(use),meanPSD(use));
                end
                use = F>=obj.TotalPowerRange(1) & ...
                      F<=obj.TotalPowerRange(2);
                totalPower(k) = trapz(F(use),meanPSD(use));
            end

            valid = ~artifactEpoch & ~excludedEpoch & ...
                all(isfinite(bandPower) & bandPower>0,2) & ...
                isfinite(totalPower) & totalPower>0;
            assert(nnz(valid)>=max(20,obj.NumStates*6), ...
                'Not enough clean epochs for kmeans; check artifact settings.');

            bp = max(bandPower,realmin);
            db = 10*log10(bp);
            rel = bsxfun(@rdivide,bandPower,max(totalPower,realmin));
            if obj.NumStates == 2
                featureNames = {'delta_dB','ratGamma_dB'};
                feat = db(:,[1 8]);
            else
                delta = bp(:,1); theta = bp(:,2);
                sigma = bp(:,4); beta = bp(:,5);
                high = bp(:,6)+bp(:,7);
                feat = [log10(delta./(theta+beta+high+realmin)), ...
                    log10(theta./delta), ...
                    log10((beta+high)./(delta+theta+realmin)), ...
                    log10(sigma./(delta+theta+beta+high+realmin))];
                featureNames = {'delta_vs_fast','theta_over_delta', ...
                    'high_over_slow','sigma_fraction_proxy'};
            end

            % Robust feature standardization (kmeans works in feature space).
            med = median(feat(valid,:),1);
            sc = 1.4826*median(abs(bsxfun(@minus,feat(valid,:),med)),1);
            for j = 1:size(feat,2)
                if ~isfinite(sc(j)) || sc(j)<=1e-10
                    sc(j) = std(feat(valid,j));
                end
                if ~isfinite(sc(j)) || sc(j)<=1e-10
                    sc(j) = 1;
                end
            end
            featuresZ = bsxfun(@rdivide,bsxfun(@minus,feat,med),sc);

            oldRNG = rng;
            cleaner = onCleanup(@()rng(oldRNG)); %#ok<NASGU>
            rng(obj.RandomSeed,'twister');
            [clusterValid,centersZ] = kmeans(featuresZ(valid,:),obj.NumStates, ...
                'Start','plus','Replicates',obj.ClusterReplicates, ...
                'EmptyAction','singleton','MaxIter',400,'Display','off');
            clusters = zeros(nEpoch,1,'uint8');
            clusters(valid) = uint8(clusterValid);

            % Tentative semantic assignment of UNSUPERVISED clusters.
            meanFeatByCluster = nan(obj.NumStates,size(feat,2));
            meanRelByCluster = nan(obj.NumStates,size(rel,2));
            for k=1:obj.NumStates
                w = valid & clusters==k;
                meanFeatByCluster(k,:) = mean(feat(w,:),1);
                meanRelByCluster(k,:) = mean(rel(w,:),1);
            end
            stageCodeByCluster = zeros(1,obj.NumStates,'uint8');
            if obj.NumStates==2
                % Uploaded rat code: cluster with higher DELTA = sleep.
                [~,sleepCl] = max(meanFeatByCluster(:,1));
                stageCodeByCluster(:) = 1;
                stageCodeByCluster(sleepCl) = 2;
                stageNames = {'Unknown','Wake-like','Sleep-like'};
            else
                % Provisional macaque heuristic:
                % NREM: strongest relative delta;
                % REM: strongest theta/delta among other clusters;
                % WAKE: remaining cluster.  Not validated without EOG/EMG.
                [~,nremCl] = max(meanRelByCluster(:,1));
                others = setdiff(1:3,nremCl);
                [~,ind] = max(meanFeatByCluster(others,2));
                remCl = others(ind);
                wakeCl = setdiff(others,remCl);
                stageCodeByCluster(nremCl) = 2;
                stageCodeByCluster(remCl) = 3;
                stageCodeByCluster(wakeCl) = 1;
                stageNames = {'Unknown','Wake-like','NREM-like','REM-like'};
                if meanFeatByCluster(remCl,2) < meanFeatByCluster(wakeCl,2)+0.05
                    warning(['Weak theta/delta separation of REM-like vs ' ...
                        'Wake-like clusters. These labels need external validation.']);
                end
            end

            stage = zeros(nEpoch,1,'uint8');
            confidence = nan(nEpoch,1);
            dist2 = nan(nEpoch,obj.NumStates);
            for j=1:obj.NumStates
                d = bsxfun(@minus,featuresZ(valid,:),centersZ(j,:));
                dist2(valid,j) = sum(d.^2,2);
            end
            distSorted = sort(dist2(valid,:),2);
            confidence(valid) = (distSorted(:,2)-distSorted(:,1)) ./ ...
                max(distSorted(:,2),eps);
            for c=1:obj.NumStates
                stage(valid & clusters==c) = stageCodeByCluster(c);
            end
            ambiguous = valid & confidence < obj.MinClusterMargin;
            stage(ambiguous) = 0;

            % Remove short isolated bouts without relabeling them as wake.
            shortBoutEpoch = false(nEpoch,1);
            minBoutN = max(1,ceil(obj.MinBoutSec/obj.EpochSec));
            for lab=1:obj.NumStates
                d = diff([false; stage==lab; false]);
                runStarts = find(d==1);
                runEnds = find(d==-1)-1;
                for j=1:numel(runStarts)
                    if runEnds(j)-runStarts(j)+1 < minBoutN
                        ii = runStarts(j):runEnds(j);
                        stage(ii) = 0;
                        shortBoutEpoch(ii) = true;
                    end
                end
            end

            labelCell = cell(nEpoch,1);
            for k=1:nEpoch
                labelCell{k}=stageNames{double(stage(k))+1};
            end
            epochTable = table(startSec,endSec,midSec,stage, ...
                labelCell,artifactEpoch,excludedEpoch,confidence, ...
                db(:,1),db(:,2),db(:,8), ...
                'VariableNames',{'StartSec','EndSec','MidSec','StageCode', ...
                'StageName','Artifact','ManualExclude','ClusterMargin', ...
                'DeltaDB','ThetaDB','RatGammaDB'});

            S = struct('Fs',obj.Fs,'epochSec',obj.EpochSec, ...
                'reference',obj.Reference,'numStates',obj.NumStates, ...
                'goodChannels',good,'stageChannels',stageCh, ...
                'epochStartSec',startSec,'epochEndSec',endSec, ...
                'epochMidSec',midSec,'bandNames',{obj.BandNames}, ...
                'bands',obj.Bands,'bandPower',bandPower, ...
                'bandPowerDB',db,'relativePower',rel, ...
                'totalPower',totalPower,'features',feat, ...
                'featureNames',{featureNames},'featuresZ',featuresZ, ...
                'cluster',clusters,'clusterCentersZ',centersZ, ...
                'clusterMeanFeatures',meanFeatByCluster, ...
                'clusterMeanRelativePower',meanRelByCluster, ...
                'stageCodeByCluster',stageCodeByCluster, ...
                'stageEpoch',stage,'stageNames',{stageNames}, ...
                'artifactEpoch',artifactEpoch, ...
                'excludedEpoch',excludedEpoch,'artifactReason',{reason}, ...
                'ambiguousEpoch',ambiguous, ...
                'shortBoutEpoch',shortBoutEpoch, ...
                'clusterMargin',confidence,'validFeatureEpoch',valid, ...
                'epochTable',epochTable, ...
                'incompleteTailSec',(nSamples-nEpoch*epochN)/obj.Fs);
        end

        function plotOverview(~, S, ioi)
            if nargin<3, ioi=[]; end
            tmin = S.epochStartSec(1)/60;
            tmax = S.epochEndSec(end)/60;
            figure('Color','w','Position',[70 60 1180 820]);
            tiledlayout(4,1,'TileSpacing','compact');

            nexttile;
            stairs(S.epochMidSec/60,double(S.stageEpoch),'LineWidth',1.15);
            ylim([-0.35 max(3,S.numStates)+0.35]);
            yticks(0:S.numStates);
            yticklabels(S.stageNames);
            xlim([tmin tmax]);
            ylabel('State');
            title(sprintf('%d-state ECoG-only provisional sleep labels (%s)', ...
                S.numStates,S.reference)); grid on;
            MacaqueECoGSleepStager.markIOIs(ioi);

            nexttile;
            y = S.relativePower(:,[1,2,5,6,7]);
            plot(S.epochMidSec/60,y,'LineWidth',0.9);
            legend({'delta','theta','beta','low gamma','high gamma'}, ...
                'Location','eastoutside');
            xlim([tmin tmax]); ylabel('Fraction of 0.5-100 Hz power');
            title('Band fractions (spectral screening features)'); grid on;
            MacaqueECoGSleepStager.markIOIs(ioi);

            nexttile;
            imagesc(S.epochMidSec/60,1:7,S.bandPowerDB(:,1:7)');
            axis xy; xlim([tmin tmax]);
            yticks(1:7); yticklabels(S.bandNames(1:7));
            ylabel('Band'); title('Log band power, averaged across staging channels');
            colormap(turbo); colorbar;
            MacaqueECoGSleepStager.markIOIs(ioi);

            nexttile;
            stairs(S.epochMidSec/60,double(S.artifactEpoch),'r', ...
                'LineWidth',1.1); hold on;
            stairs(S.epochMidSec/60,double(S.excludedEpoch),'k--', ...
                'LineWidth',1.1);
            ylim([-0.1 1.3]); xlim([tmin tmax]); yticks([0 1]);
            ylabel('Rejected'); xlabel('Recording time (min)');
            legend({'Detected artifact','Manual exclude'},'Location','eastoutside');
            title('Rejected epochs (not imputed)'); grid on;
            MacaqueECoGSleepStager.markIOIs(ioi);
        end

        function plotClusters(~, S)
            figure('Color','w','Position',[100 100 700 520]);
            hold on;
            valid = S.validFeatureEpoch;
            cc = lines(max(3,S.numStates));
            % For the 2-class model use the original rat power plane.
            % For 3 classes use two interpretable spectral ratios.
            if S.numStates == 2
                xx = S.features(:,1); yy = S.features(:,2);
                xlabel('Delta power (dB)'); ylabel('40-70 Hz power (dB)');
            else
                xx = S.features(:,1); yy = S.features(:,2);
                xlabel('log10[delta / (theta+beta+gamma)]');
                ylabel('log10[theta / delta]');
            end
            for lab=1:S.numStates
                idx=valid & S.stageEpoch==lab;
                scatter(xx(idx),yy(idx),22,cc(lab,:),'filled', ...
                    'DisplayName',S.stageNames{lab+1});
            end
            idx = valid & S.stageEpoch==0;
            if any(idx)
                scatter(xx(idx),yy(idx),12,[.6 .6 .6], ...
                    'DisplayName','Unknown/ambiguous');
            end
            grid on; legend('Location','best');
            title('Epoch-level spectral clustering: provisional labels');
        end

        function T = summarizeIOIs(~,S,intervals)
            assert(isnumeric(intervals) && size(intervals,2)==2 && ...
                all(intervals(:,2)>intervals(:,1),'all'), ...
                'intervals must have rows [startSec endSec].');
            n=size(intervals,1);
            wake=nan(n,1); second=nan(n,1);
            rem=nan(n,1); unknown=nan(n,1);
            nEpochs=zeros(n,1); mainState=repmat({''},n,1);
            for i=1:n
                idx = S.epochMidSec>=intervals(i,1) & ...
                      S.epochMidSec<intervals(i,2);
                nEpochs(i)=nnz(idx);
                if nEpochs(i)==0
                    mainState{i}='No epochs'; continue;
                end
                s=S.stageEpoch(idx);
                wake(i)=mean(s==1);
                second(i)=mean(s==2);
                if S.numStates==3
                    rem(i)=mean(s==3);
                end
                unknown(i)=mean(s==0);
                f=[wake(i),second(i)];
                if S.numStates==3, f(3)=rem(i); end
                [maxFraction,lab]=max(f);
                if maxFraction==0
                    mainState{i}='Unknown';
                else
                    mainState{i}=S.stageNames{lab+1};
                end
            end
            T = table(intervals(:,1),intervals(:,2),nEpochs,mainState, ...
                wake,second,rem,unknown, ...
                'VariableNames',{'StartSec','EndSec','NumEpochs', ...
                'DominantState','WakeLikeFraction', ...
                'SleepOrNREMLikeFraction','REMLikeFraction', ...
                'UnknownFraction'});
        end

        function sampleStage = expandToSamples(~,S,nSamples)
            % Convert compact epoch labels to one code per raw sample.
            nEpochSamples=round(S.epochSec*S.Fs);
            sampleStage=zeros(nSamples,1,'uint8');
            usable=min(nSamples,numel(S.stageEpoch)*nEpochSamples);
            labels=repelem(S.stageEpoch,nEpochSamples);
            sampleStage(1:usable)=labels(1:usable);
            % Remaining incomplete epoch stays Unknown=0.
        end
    end

    methods (Access=private)
        function validateConfiguration(obj,X)
            assert(isnumeric(X) && ismatrix(X) && size(X,1)>size(X,2), ...
                'X must be [time samples x channels].');
            assert(obj.Fs>0 && obj.EpochSec>0 && obj.WelchWindowSec>0, ...
                'Fs/EpochSec/WelchWindowSec must be >0.');
            assert(any(obj.NumStates==[2 3]),'NumStates must be 2 or 3.');
            assert(any(strcmpi(obj.Reference,{'original','CAR'})), ...
                'Reference must be original or CAR.');
            assert(obj.WelchOverlapFraction>=0 && obj.WelchOverlapFraction<1, ...
                'WelchOverlapFraction must be in [0,1).');
            assert(obj.ArtifactZ>0 && obj.ArtifactMinSamples>=1, ...
                'Invalid artifact parameters.');
            assert(size(obj.Bands,1)==8 && numel(obj.BandNames)==8, ...
                'Expected 8 bands in standard order (delta...ratGamma).');
            assert(all(obj.Bands(:,1)>0 & obj.Bands(:,1)<obj.Bands(:,2)), ...
                'Invalid frequency bands.');
            assert(all(obj.Bands(:,2)<obj.Fs/2), ...
                'Band cutoff must be below Nyquist.');
            assert(isempty(obj.ExcludeIntervals) || ...
                (size(obj.ExcludeIntervals,2)==2 && ...
                 all(obj.ExcludeIntervals(:,2)>obj.ExcludeIntervals(:,1))), ...
                'ExcludeIntervals must be a [start end] matrix.');
            assert(obj.MinClusterMargin>=0 && obj.MinClusterMargin<1, ...
                'MinClusterMargin must be in [0,1).');
        end

        function ch=channelsOrAll(~,ch,nCh)
            if isempty(ch),ch=1:nCh;end
            ch=unique(ch(:)','stable');
            assert(all(ch==fix(ch)) && all(ch>=1 & ch<=nCh), ...
                'Invalid channel indices.');
        end
    end

    methods (Static, Access=private)
        function markIOIs(ioi)
            if isempty(ioi),return;end
            ax=gca;
            yl=ylim(ax);
            wasHeld=ishold(ax);
            hold(ax,'on');
            for j=1:size(ioi,1)
                xx=ioi(j,:)/60;
                plot(ax,[xx(1) xx(1)],yl,'--','Color',[.35 .35 .35], ...
                    'HandleVisibility','off');
                plot(ax,[xx(2) xx(2)],yl,'--','Color',[.35 .35 .35], ...
                    'HandleVisibility','off');
            end
            if ~wasHeld,hold(ax,'off');end
        end
    end
end
