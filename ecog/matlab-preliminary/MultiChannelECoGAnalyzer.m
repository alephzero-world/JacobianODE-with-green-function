classdef MultiChannelECoGAnalyzer < handle
    % Multi-channel ECoG spectral screening + ACF/coherence/local VAR(1).
    % Input X: [samples x channels], all channels synchronized, same reference.
    % Requires Signal Processing Toolbox (spectrogram, hann, mscohere, butter,
    % filtfilt, hilbert, resample). No Statistics Toolbox required.
    % Scores match MultiscaleECoGAnalyzer (single-channel predecessor).
    properties
        Fs = 1000
        GoodChannels = []            % []: all channels, except manually excluded
        Percentile = 95
        BaselineIntervals = []       % [start_s end_s] rows; [] = full recording
        SmoothSec = 20
        HopSec = 0.25
        WindowSec = [4 2 0.5]       % low/mid/high STFT windows, seconds
        SplitHz = [13 30]
        Bands = [1 4; 4 8; 8 13; 13 30; 30 55; 65 120]
        BandNames = {'delta','theta','alpha','beta','low gamma','high gamma'}
        ScoreReference = 'CAR'       % 'CAR' or 'original'
        MinConcurrentBands = 2
        ACFMaxLagSec = 5
        EnvelopeBands = [1 4; 30 55] % separate ACF of amplitude envelopes
        CoherenceMaxHz = 120
        LinearTargetFs = 100         % must be > 2*LinearLowpassHz
        LinearLowpassHz = 40         % deliberately excludes >40Hz for VAR fit
        LinearPCs = 6
        LinearRidge = 1e-3
    end
    methods
        function obj = MultiChannelECoGAnalyzer(fs)
            if nargin >= 1, obj.Fs = fs; end
        end

        function R = compute(obj,X)
            % Recompute original and CAR scores for all good channels.
            obj.checkInput(X);
            [N,nCh] = size(X);
            good = obj.getGood(nCh);
            common = mean(double(X(:,good)),2);
            halfMax = max(obj.WindowSec)/2;
            t = (halfMax:obj.HopSec:(N-1)/obj.Fs-halfMax)';
            assert(numel(t)>=10,'Not enough spectrogram time samples.');
            baseMask = obj.baselineMask(t);
            assert(nnz(baseMask)>=10,'Baseline must have >=10 spectral samples.');
            nT = numel(t); nB = size(obj.Bands,1); nG = numel(good);
            % Only band powers/scores are saved, not full spectrogram tensors.
            original = obj.emptyScores(nT,nB,nG);
            CAR = obj.emptyScores(nT,nB,nG);
            for k = 1:nG
                x = double(X(:,good(k)));
                original = obj.fillScores(original,k,obj.signalScores(x,t,baseMask));
                CAR = obj.fillScores(CAR,k,obj.signalScores(x-common,t,baseMask));
                if mod(k,16)==0 || k==nG
                    fprintf('Multichannel spectral scoring: %d/%d channels\n',k,nG);
                end
            end
            R = struct('t',t,'goodChannels',good,'baselineMask',baseMask,...
                'original',original,'CAR',CAR,...
                'settings',obj.settingsStruct(),...
                'commonAverage',[]); % do NOT duplicate very long common signal
        end

        function ranking = rankChannels(obj,R,reference,interval)
            % Rank channels by mean Mbar over interval [t0 t1] in seconds.
            % Columns are ORIGINAL channel numbers (not within-good indices).
            if nargin<3 || isempty(reference), reference=obj.ScoreReference; end
            if nargin<4 || isempty(interval), use=true(size(R.t));
            else, use=R.t>=interval(1) & R.t<=interval(2); end
            assert(any(use),'No score timestamps inside interval.');
            s = obj.refResult(R,reference);
            avg = mean(s.Mbar(use,:),1)';
            duty = mean(s.C(use,:)>=obj.MinConcurrentBands,1)';
            peak = max(s.Mbar(use,:),[],1)';
            [~,order] = sort(avg,'descend');
            ranking = table(R.goodChannels(order)',avg(order),duty(order),peak(order),...
                'VariableNames',{'Channel','MeanMbar','ConcurrentDuty','PeakMbar'});
        end

        function selected = selectComplementary(obj,X,R,interval,nSelect,reference,maxAbsCorr)
            % Greedy top-ranked but nonredundant (low |Pearson correlation|).
            % Correlations refer to raw selected interval, not causal independence.
            if nargin<6 || isempty(reference), reference=obj.ScoreReference; end
            if nargin<7 || isempty(maxAbsCorr), maxAbsCorr=0.85; end
            tbl=obj.rankChannels(R,reference,interval);
            idx=(max(1,1+floor(interval(1)*obj.Fs)):min(size(X,1),ceil(interval(2)*obj.Fs)))';
            assert(numel(idx)>5,'Selection interval too short.');
            selected=[];
            for i=1:height(tbl)
                c=tbl.Channel(i);
                candidate=double(X(idx,c));
                if strcmpi(reference,'CAR')
                    % Subtract same reference, computed over all good channels.
                    candidate=candidate-mean(double(X(idx,R.goodChannels)),2);
                end
                pass=true;
                for j=1:numel(selected)
                    other=double(X(idx,selected(j)));
                    if strcmpi(reference,'CAR')
                        other=other-mean(double(X(idx,R.goodChannels)),2);
                    end
                    C=corrcoef(candidate,other);
                    if all(isfinite(C(:))) && abs(C(1,2))>=maxAbsCorr
                        pass=false; break;
                    end
                end
                if pass, selected(end+1)=c; end %#ok<AGROW>
                if numel(selected)==nSelect, break; end
            end
            if numel(selected)<nSelect
                warning('Found only %d channels meeting the correlation criterion.',numel(selected));
            end
        end

        function A=analyzeInterval(obj,X,R,interval,channels,reference)
            % Detailed follow-up for a short, selected time interval.
            if nargin<6 || isempty(reference), reference=obj.ScoreReference; end
            assert(numel(interval)==2 && interval(2)>interval(1),'Need [start end].');
            assert(all(ismember(channels,R.goodChannels)),'Channels must be good channels.');
            i0=max(1,1+floor(interval(1)*obj.Fs));
            i1=min(size(X,1),floor(interval(2)*obj.Fs));
            assert(i1-i0>obj.Fs*obj.ACFMaxLagSec,...
                'Interval too short relative to ACFMaxLagSec.');
            Y=double(X(i0:i1,channels));
            if strcmpi(reference,'CAR')
                Y=Y-mean(double(X(i0:i1,R.goodChannels)),2);
            elseif ~strcmpi(reference,'original')
                error('Reference must be original or CAR.');
            end
            % Each channel is normalized independently for comparable ACF.
            maxLag=min(round(obj.ACFMaxLagSec*obj.Fs),size(Y,1)-2);
            rawACF=zeros(maxLag+1,numel(channels));
            envelopeACF=nan(maxLag+1,numel(channels),size(obj.EnvelopeBands,1));
            for j=1:numel(channels)
                rawACF(:,j)=obj.fftACF(Y(:,j),maxLag);
                for b=1:size(obj.EnvelopeBands,1)
                    edges=obj.EnvelopeBands(b,:);
                    [bb,aa]=butter(3,edges/(obj.Fs/2),'bandpass');
                    filtered=filtfilt(bb,aa,Y(:,j));
                    envelope=abs(hilbert(filtered));
                    envelopeACF(:,j,b)=obj.fftACF(envelope,maxLag);
                end
            end
            % Pairwise magnitude-squared coherence; only selected channels.
            nCh=numel(channels); pairs=nchoosek(1:nCh,2);
            win=min(round(2*obj.Fs),floor(size(Y,1)/3));
            win=max(32,win); nfft=max(2^nextpow2(win),round(obj.Fs*2));
            if isempty(pairs)
                coherence=[]; f=[];
            else
                for k=1:size(pairs,1)
                    [coh,f0]=mscohere(Y(:,pairs(k,1)),Y(:,pairs(k,2)),...
                        hann(win,'periodic'),floor(win/2),nfft,obj.Fs);
                    if k==1
                        keep=f0<=obj.CoherenceMaxHz;
                        f=f0(keep); coherence=zeros(nnz(keep),size(pairs,1));
                    end
                    coherence(:,k)=coh(keep);
                end
            end
            A=struct('reference',reference,'channels',channels(:)',...
                'interval',interval,'lagSec',(0:maxLag)'/obj.Fs,...
                'rawACF',rawACF,'envelopeACF',envelopeACF,...
                'envelopeBands',obj.EnvelopeBands,'coherenceFreq',f,...
                'coherence',coherence,'pairs',pairs,...
                'medianCoherence',mean(coherence,2));
        end

        function L=fitLocalLinear(obj,X,R,interval,channels,reference)
            % Exploratory local linear model z(k+1) = A*z(k) after PCA.
            % Discrete A is fitted in reduced state space, NOT ground-truth J.
            % Only frequencies below LinearLowpassHz enter this fit.
            if nargin<6 || isempty(reference), reference=obj.ScoreReference; end
            assert(obj.LinearTargetFs>2*obj.LinearLowpassHz,...
                'LinearTargetFs must exceed twice the low-pass cutoff.');
            i0=max(1,1+floor(interval(1)*obj.Fs));
            i1=min(size(X,1),floor(interval(2)*obj.Fs));
            assert(i1-i0>obj.Fs*5,'Need at least ~5 seconds.');
            Y=double(X(i0:i1,channels));
            if strcmpi(reference,'CAR')
                Y=Y-mean(double(X(i0:i1,R.goodChannels)),2);
            elseif ~strcmpi(reference,'original')
                error('Unknown reference.');
            end
            [b,a]=butter(4,obj.LinearLowpassHz/(obj.Fs/2),'low');
            Y=filtfilt(b,a,Y);
            [p,q]=rat(obj.LinearTargetFs/obj.Fs,1e-10);
            Y=resample(Y,p,q);
            Y=Y-mean(Y,1);
            s=std(Y,0,1); s(s<1e-10)=1;
            Y=Y./s;
            [U,S,V]=svd(Y,'econ');
            d=min([obj.LinearPCs,size(V,2),size(Y,1)-2]);
            z=U(:,1:d)*S(1:d,1:d);
            % Fit A in row orientation: Znext ~= Znow * B; A=B'.
            Z0=z(1:end-1,:); Z1=z(2:end,:);
            ridge=obj.LinearRidge*trace(Z0'*Z0)/max(d,1);
            B=(Z0'*Z0+ridge*eye(d))\(Z0'*Z1);
            A=B';
            lambda=log(eig(A))*obj.LinearTargetFs;
            prediction=Z0*B;
            r2=1-sum((Z1-prediction).^2,'all')/max(eps,sum((Z1-mean(Z1,1)).^2,'all'));
            L=struct('A',A,'continuousEigenvalues',lambda,'timeStepSec',1/obj.LinearTargetFs,...
                'PCs',d,'explainedFraction',sum(diag(S(1:d,1:d)).^2)/sum(diag(S).^2),...
                'oneStepR2',r2,'reference',reference,'interval',interval,...
                'channels',channels,'PCAloadings',V(:,1:d));
        end

        function plotOverview(obj,R,reference)
            if nargin<3 || isempty(reference), reference=obj.ScoreReference; end
            s=obj.refResult(R,reference);
            figure('Color','w','Name',['Multichannel screen: ' reference],...
                'Position',[70 70 1250 750]);
            tiledlayout(3,1,'TileSpacing','compact');
            nexttile;
            imagesc(R.t,R.goodChannels,s.Mbar'); axis xy; colorbar;
            ylabel('Channel ID'); title([reference ': \bar M(t;T)']);
            nexttile;
            imagesc(R.t,R.goodChannels,s.C'); axis xy; colorbar;
            ylabel('Channel ID'); title('C(t), active band count');
            nexttile;
            plot(R.t,mean(s.Mbar,2),'LineWidth',1.5); hold on;
            plot(R.t,median(s.Mbar,2),'LineWidth',1.1); hold off;
            xlabel('Time (s)'); ylabel('Population score');
            legend('Across-channel mean','Across-channel median','Location','best');
            title('Aggregate multiscale score (descriptive only)');
        end

        function plotInterval(~,A)
            n=numel(A.channels);
            figure('Color','w','Name','Selected segment: ACF and coherence',...
                'Position',[80 80 1200 700]);
            tiledlayout(2,2,'TileSpacing','compact');
            nexttile;
            plot(A.lagSec,A.rawACF); xlabel('Lag (s)'); ylabel('ACF');
            title(['Raw ACF (' A.reference ')']);
            nexttile;
            plot(A.lagSec,squeeze(mean(A.envelopeACF,2)));
            xlabel('Lag (s)'); ylabel('Envelope ACF');
            leg=cell(size(A.envelopeBands,1),1);
            for k=1:numel(leg)
                leg{k}=sprintf('%g-%g Hz',A.envelopeBands(k,:));
            end
            legend(leg,'Location','best'); title('Mean across selected channels');
            nexttile;
            if ~isempty(A.coherence)
                plot(A.coherenceFreq,A.coherence,'Color',[0.75 0.75 0.75]); hold on;
                plot(A.coherenceFreq,A.medianCoherence,'k','LineWidth',2); hold off;
                xlabel('Frequency (Hz)'); ylabel('Magnitude-squared coherence');
                title('Pairs (gray), average (black)');
            else
                text(.1,.5,'Need >=2 selected channels.'); axis off;
            end
            nexttile;
            if n>=2
                bandAvg=zeros(n);
                use=A.coherenceFreq>=1 & A.coherenceFreq<=min(120,max(A.coherenceFreq));
                for k=1:size(A.pairs,1)
                    val=mean(A.coherence(use,k));
                    bandAvg(A.pairs(k,1),A.pairs(k,2))=val;
                    bandAvg(A.pairs(k,2),A.pairs(k,1))=val;
                end
                imagesc(bandAvg); axis image; colorbar;
                xticks(1:n); yticks(1:n);
                xticklabels(string(A.channels)); yticklabels(string(A.channels));
                xlabel('Channel'); ylabel('Channel');
                title('Mean coherence, 1-120 Hz');
            else
                axis off;
            end
        end
    end

    methods (Access=private)
        function checkInput(obj,X)
            validateattributes(X,{'numeric'},{'2d','real','finite','nonempty'});
            [N,nCh]=size(X);
            assert(nCh>=2,'At least 2 channels needed for CAR.');
            assert(obj.Fs>2*max(obj.Bands(:)),'Frequency bands exceed Nyquist.');
            assert(N/obj.Fs>2*max(obj.WindowSec),'Recording too short.');
            assert(obj.Percentile>0 && obj.Percentile<100,'Percentile out of range.');
            assert(obj.HopSec>0 && obj.SmoothSec>0,'Invalid hop/smoothing.');
            assert(numel(obj.WindowSec)==3 && all(obj.WindowSec>obj.HopSec),...
                'Each STFT window must be greater than HopSec.');
            assert(numel(obj.BandNames)==size(obj.Bands,1),'Band names mismatch.');
            assert(all(obj.Bands(:,1)<obj.Bands(:,2)),'Invalid bands.');
            obj.getGood(nCh);
        end
        function good=getGood(obj,nCh)
            good=obj.GoodChannels;
            if isempty(good), good=1:nCh; end
            good=unique(good(:)','stable');
            assert(numel(good)>=2 && all(good==fix(good)) && ...
                all(good>=1 & good<=nCh),'Invalid GoodChannels.');
        end
        function base=baselineMask(obj,t)
            if isempty(obj.BaselineIntervals),base=true(size(t));return;end
            intervals=obj.BaselineIntervals;
            assert(size(intervals,2)==2 && all(intervals(:,2)>intervals(:,1)),...
                'BaselineIntervals must be [start end] rows.');
            base=false(size(t));
            for k=1:size(intervals,1)
                base=base | (t>=intervals(k,1) & t<=intervals(k,2));
            end
        end
        function s=emptyScores(~,nT,nB,nCh)
            s=struct('power',zeros(nT,nB,nCh,'single'),...
                'logPower',zeros(nT,nB,nCh,'single'),...
                'threshold',zeros(nB,nCh),...
                'active',false(nT,nB,nCh),...
                'C',zeros(nT,nCh,'uint8'),...
                'M',zeros(nT,nCh,'single'),...
                'Mbar',zeros(nT,nCh,'single'));
        end
        function out=fillScores(~,out,k,s)
            out.power(:,:,k)=single(s.power);
            out.logPower(:,:,k)=single(s.logPower);
            out.threshold(:,k)=s.threshold(:);
            out.active(:,:,k)=s.active;
            out.C(:,k)=uint8(s.C);
            out.M(:,k)=single(s.M);
            out.Mbar(:,k)=single(s.Mbar);
        end
        function r=signalScores(obj,x,tGrid,baseMask)
            nB=size(obj.Bands,1);
            power=zeros(numel(tGrid),nB);
            for g=1:3
                switch g
                    case 1, ix=find(obj.Bands(:,2)<=obj.SplitHz(1));
                    case 2, ix=find(obj.Bands(:,1)>=obj.SplitHz(1) & obj.Bands(:,2)<=obj.SplitHz(2));
                    case 3, ix=find(obj.Bands(:,1)>=obj.SplitHz(2));
                end
                if isempty(ix),continue;end
                win=round(obj.WindowSec(g)*obj.Fs);
                hop=max(1,round(obj.HopSec*obj.Fs));
                nfft=2^nextpow2(max(win,ceil(2*obj.Fs)));
                [~,f,tt,P]=spectrogram(x,hann(win,'periodic'),win-hop,nfft,obj.Fs,'psd');
                for b=reshape(ix,1,[])
                    mask=f>=obj.Bands(b,1) & f<obj.Bands(b,2);
                    assert(nnz(mask)>=2,'Not enough spectral bins in band %d.',b);
                    p=trapz(f(mask),P(mask,:),1);
                    power(:,b)=interp1(tt,p,tGrid,'linear');
                end
            end
            assert(all(isfinite(power(:))),'Nonfinite band power: check STFT parameters.');
            lp=log10(max(power,realmin));
            sorted=sort(lp(baseMask,:),1);
            n=size(sorted,1); h=1+(n-1)*obj.Percentile/100;
            lo=floor(h);hi=ceil(h);
            thr=sorted(lo,:)+(h-lo)*(sorted(hi,:)-sorted(lo,:));
            active=lp>thr;
            C=sum(active,2);
            fc=sqrt(prod(obj.Bands,2));
            weights=triu(abs(log2(fc./fc')),1);
            M=sum((double(active)*weights).*double(active),2);
            Mbar=movmean(M,max(1,round(obj.SmoothSec/obj.HopSec)),'Endpoints','shrink');
            r=struct('power',power,'logPower',lp,'threshold',thr,...
                'active',active,'C',C,'M',M,'Mbar',Mbar);
        end
        function acf=fftACF(~,x,maxLag)
            x=double(x(:)); x=x-mean(x);
            N=numel(x); nfft=2^nextpow2(2*N-1);
            Y=fft(x,nfft);
            a=real(ifft(abs(Y).^2));
            a=a(1:maxLag+1);
            % Biased (non-edge-inflated) normalization; lag0 = 1.
            acf=a/max(a(1),realmin);
        end
        function r=refResult(~,R,reference)
            switch lower(char(reference))
                case 'car',r=R.CAR;
                case 'original',r=R.original;
                otherwise,error('Reference must be CAR or original.');
            end
        end
        function s=settingsStruct(obj)
            s=struct('Fs',obj.Fs,'Percentile',obj.Percentile,...
                'BaselineIntervals',obj.BaselineIntervals,'SmoothSec',obj.SmoothSec,...
                'HopSec',obj.HopSec,'WindowSec',obj.WindowSec,...
                'Bands',obj.Bands,'BandNames',{obj.BandNames},...
                'MinConcurrentBands',obj.MinConcurrentBands);
        end
    end
end
