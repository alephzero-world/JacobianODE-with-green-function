function [S, tauTable] = compareECoGACFTimescales(X, N, an, channels, intervals, reference, opts)
% COMPAREECOGACFTIMESCALES  Compare raw/envelope ACFs across channels & IOIs.
%
% [S,T] = compareECoGACFTimescales(X,N,an,[60 125 61 52 39], ...
%                                 [1500 1525; 2300 2325],'CAR');
%
% Inputs
%   X          : [samples x channels] synchronized ECoG (original reference)
%   N          : output of MultiChannelECoGAnalyzer.compute(X)
%   an         : MultiChannelECoGAnalyzer handle (uses Fs, Bands, BandNames,
%                ACFMaxLagSec). Neither an nor N is modified.
%   channels   : original channel IDs, not indices into N.goodChannels
%   intervals  : [start_s, end_s] per IOI (one or more rows)
%   reference  : 'original' or 'CAR' (same CAR as original N computation)
%   opts       : optional struct:
%       .MaxLagSec (default an.ACFMaxLagSec)
%       .ACFSmoothSec (default 0.05; envelope ACF only, for crossing)
%       .HoldBelowSec (default 0.1; robust consecutive below 1/e requirement)
%       .MakePlots (default true)
%       .FilterOrder (default 3)
%
% Outputs
%   S.lagSec       [lags x 1]
%   S.rawACF       [lags x channel x IOI]
%   S.envelopeACF  [lags x channel x band x IOI]
%   S.rawTau       [channel x IOI]                 (seconds)
%   S.envelopeTau  [channel x band x IOI]          (seconds)
%   S.rawStatus, S.envelopeStatus: labels for crossing quality
%   T             : long-form table with every channel / IOI / band
%
% Timescale definition: first sustained 1/e crossing of the normalized ACF.
% Important: for an oscillatory RAW ACF this is a first decorrelation time,
% NOT the damping-envelope time constant. For amplitude-envelope ACF, this
% describes amplitude-modulation decorrelation, not a Jacobian eigenvalue.
%
% Requires Signal Processing Toolbox (butter, filtfilt, hilbert, hann).

    if nargin < 6 || isempty(reference), reference = 'CAR'; end
    if nargin < 7 || isempty(opts), opts = struct(); end
    assert(isstruct(opts), 'opts must be a struct.');
    fs = an.Fs;
    opts = setDefault(opts, 'MaxLagSec', an.ACFMaxLagSec);
    opts = setDefault(opts, 'ACFSmoothSec', 0.05);
    opts = setDefault(opts, 'HoldBelowSec', 0.1);
    opts = setDefault(opts, 'FilterOrder', 3);
    opts = setDefault(opts, 'MakePlots', true);

    validateattributes(X, {'numeric'}, {'2d','real','finite','nonempty'});
    channels = channels(:)';
    assert(~isempty(channels) && numel(unique(channels))==numel(channels), ...
        'channels must be a nonempty list of distinct channel IDs.');
    assert(all(ismember(channels, N.goodChannels)), ...
        'All selected channels must belong to N.goodChannels.');
    assert(size(X,2)>=max(N.goodChannels), 'X must have the original channel indexing.');
    assert(size(intervals,2)==2 && ~isempty(intervals) && ...
        all(intervals(:,2)>intervals(:,1)) && all(intervals(:)>=0) && ...
        all(intervals(:,2)<size(X,1)/fs), ...
        'IOIs must be [start end] seconds within recording.');
    reference = char(reference);
    assert(strcmpi(reference,'CAR') || strcmpi(reference,'original'), ...
        'reference must be CAR or original.');
    assert(opts.MaxLagSec>0 && opts.ACFSmoothSec>=0 && ...
        opts.HoldBelowSec>=0 && opts.FilterOrder>=1, 'Invalid options.');
    assert(all((intervals(:,2)-intervals(:,1)) > 2.5*opts.MaxLagSec), ...
        'Each IOI must be longer than 2.5 x MaxLagSec.');

    bands=an.Bands;
    names=an.BandNames;
    nb=size(bands,1); nc=numel(channels); ni=size(intervals,1);
    assert(numel(names)==nb, 'Band labels and band definitions differ.');
    assert(max(bands(:))<fs/2, 'Bands must be below Nyquist.');
    maxLag=round(opts.MaxLagSec*fs);
    lag=(0:maxLag)'/fs;

    rawACF=nan(maxLag+1,nc,ni);
    envACF=nan(maxLag+1,nc,nb,ni);
    rawTau=nan(nc,ni);
    envTau=nan(nc,nb,ni);
    rawStatus=cell(nc,ni);
    envStatus=cell(nc,nb,ni);

    % Precompute bandpass filters; same 3rd-order Butterworth definition
    % as in the original analyzeInterval implementation.
    bCoef=cell(nb,1); aCoef=cell(nb,1);
    for b=1:nb
        [bCoef{b},aCoef{b}]=butter(opts.FilterOrder,bands(b,:)/(fs/2),'bandpass');
    end

    for k=1:ni
        i0=max(1,1+floor(intervals(k,1)*fs));
        i1=min(size(X,1),floor(intervals(k,2)*fs));
        Y=double(X(i0:i1,channels));
        if strcmpi(reference,'CAR')
            % CAR must subtract mean of ALL N.goodChannels, not just the
            % subset currently selected for comparison.
            carMean=mean(double(X(i0:i1,N.goodChannels)),2);
            Y=Y-carMean;
        end
        for c=1:nc
            y=Y(:,c);
            rawACF(:,c,k)=acfFFT(y,maxLag);
            [rawTau(c,k),rawStatus{c,k}]=efold( ...
                rawACF(:,c,k), lag, 0, opts.HoldBelowSec);
            for b=1:nb
                yf=filtfilt(bCoef{b},aCoef{b},y);
                env=abs(hilbert(yf));
                envACF(:,c,b,k)=acfFFT(env,maxLag);
                [envTau(c,b,k),envStatus{c,b,k}]=efold( ...
                    envACF(:,c,b,k),lag,opts.ACFSmoothSec,opts.HoldBelowSec);
            end
        end
        fprintf('ACF comparison: IOI %d/%d (%.1f-%.1f s)\n',k,ni,intervals(k,1),intervals(k,2));
    end

    S=struct('reference',reference,'channels',channels, ...
        'intervals',intervals,'lagSec',lag,'bands',bands, ...
        'bandNames',{names},'rawACF',rawACF,'envelopeACF',envACF, ...
        'rawTau',rawTau,'envelopeTau',envTau, ...
        'rawStatus',{rawStatus},'envelopeStatus',{envStatus}, ...
        'definition','First sustained 1/e crossing (raw: decorrelation; envelope: modulation)', ...
        'options',opts);

    % Long-format table: one row per channel x IOI x (raw + all bands).
    total=nc*ni*(nb+1);
    channelCol=zeros(total,1); startCol=zeros(total,1); endCol=zeros(total,1);
    bandCol=cell(total,1); tauCol=nan(total,1); statusCol=cell(total,1);
    r=0;
    for k=1:ni
        for c=1:nc
            for b=0:nb
                r=r+1;
                channelCol(r)=channels(c);
                startCol(r)=intervals(k,1); endCol(r)=intervals(k,2);
                if b==0
                    bandCol{r}='raw'; tauCol(r)=rawTau(c,k);
                    statusCol{r}=rawStatus{c,k};
                else
                    bandCol{r}=names{b}; tauCol(r)=envTau(c,b,k);
                    statusCol{r}=envStatus{c,b,k};
                end
            end
        end
    end
    tauTable=table(channelCol,startCol,endCol,bandCol,tauCol,statusCol, ...
        'VariableNames',{'Channel','StartSec','EndSec','Signal','TauSec','Status'});

    if opts.MakePlots
        plotComparison(S);
    end
end

function opts=setDefault(opts,field,value)
    if ~isfield(opts,field) || isempty(opts.(field)), opts.(field)=value; end
end

function a=acfFFT(x,maxLag)
    x=double(x(:)); x=x-mean(x);
    n=numel(x);
    v=real(ifft(abs(fft(x,2^nextpow2(2*n-1))).^2));
    a=v(1:maxLag+1);
    if a(1)<=eps*max(1,n)
        a(:)=NaN;
    else
        a=a/a(1);
    end
end

function [tau,status]=efold(y,lag,smoothSec,holdSec)
    tau=NaN; status='no_crossing';
    if any(~isfinite(y))
        status='invalid_acf'; return;
    end
    dt=lag(2)-lag(1);
    if smoothSec>0
        % Smooth for threshold detection only; preserve the underlying ACF
        % separately in the output and plots.
        nsm=max(1,round(smoothSec/dt));
        yTest=movmean(y,nsm,'Endpoints','shrink');
        yTest(1)=1;
    else
        yTest=y;
    end
    limit=exp(-1);
    nHold=max(1,round(holdSec/dt));
    below=yTest<=limit;
    for i=2:(numel(yTest)-nHold+1)
        if all(below(i:i+nHold-1))
            % Interpolate threshold between the last point above 1/e and
            % the crossing; if previous point is already below, use lag(i).
            if yTest(i-1)>limit && yTest(i)<yTest(i-1)
                frac=(yTest(i-1)-limit)/(yTest(i-1)-yTest(i));
                tau=lag(i-1)+frac*dt;
            else
                tau=lag(i);
            end
            status='crossed';return;
        end
    end
end

function plotComparison(S)
    t=S.lagSec; nc=numel(S.channels); ni=size(S.intervals,1);
    nb=size(S.bands,1); colors=lines(ni);
    labels=cell(ni,1);
    for k=1:ni
        labels{k}=sprintf('IOI %d: %.0f-%.0f s',k,S.intervals(k,1),S.intervals(k,2));
    end

    % Figure 1: RAW ACF for every channel, IOIs overlaid.
    figure('Color','w','Name',['Raw ACF comparison - ' S.reference], ...
        'Position',[60 60 1100 max(450,160*nc)]);
    tiledlayout(nc,1,'TileSpacing','compact');
    for c=1:nc
        ax=nexttile; hold(ax,'on');
        for k=1:ni
            plot(ax,t,S.rawACF(:,c,k),'Color',colors(k,:),'LineWidth',1.1);
        end
        yline(ax,exp(-1),':','Color',[.5 .5 .5]);
        xlim(ax,[0 t(end)]); ylim(ax,[-1 1.05]);grid(ax,'on');
        ylabel(ax,sprintf('Ch %d',S.channels(c)));
        if c==1
            legend(ax,labels,'Location','northeastoutside');
            title(ax,['Raw ACF - ' S.reference]);
        end
    end
    xlabel('Lag (s)');

    % Figure 2: Envelope ACF: band (rows) x IOI (columns).
    % Within each subplot, overlay CHANNELS, not IOIs. This enables
    % cross-channel comparison for a fixed time interval and frequency band.
    channelColors=lines(nc);
    channelLabels=arrayfun(@(ch)sprintf('Ch %d',ch),S.channels, ...
        'UniformOutput',false);
    figure('Color','w','Name',['Envelope ACF by IOI and band - ' S.reference], ...
        'Position',[65 65 max(1100,310*ni) max(850,160*nb)]);
    tl=tiledlayout(nb,ni,'TileSpacing','compact','Padding','compact');
    for b=1:nb
        for k=1:ni
            ax=nexttile; hold(ax,'on');
            channelLines=gobjects(1,nc);
            for c=1:nc
                channelLines(c)=plot(ax,t,S.envelopeACF(:,c,b,k), ...
                    'Color',channelColors(c,:),'LineWidth',1.1);
            end
            yline(ax,exp(-1),':','Color',[.5 .5 .5], ...
                'HandleVisibility','off');
            xlim(ax,[0 t(end)]); ylim(ax,[-0.35 1.05]);
            grid(ax,'on');
            if b==1
                title(ax,sprintf('IOI %d: %.0f-%.0f s',k, ...
                    S.intervals(k,1),S.intervals(k,2)));
            end
            if k==1,ylabel(ax,S.bandNames{b});end
            if b==nb,xlabel(ax,'Lag (s)');end
            if b==1 && k==ni
                legend(ax,channelLines,channelLabels, ...
                    'Location','northeastoutside');
            end
        end
    end
    title(tl,['Envelope ACF: channels overlaid within each band and IOI (' ...
        S.reference ')']);

    % Figure 3: e-folding estimates as channel x IOI heatmaps.
    figure('Color','w','Name',['ACF decay comparison - ' S.reference], ...
        'Position',[70 70 1200 850]);
    tiledlayout(2,4,'TileSpacing','compact');
    ax=nexttile;
    plotTauHeatmap(ax,S.rawTau,S.channels,labels,'Raw ACF: first 1/e decorrelation');
    for b=1:nb
        ax=nexttile;
        plotTauHeatmap(ax,squeeze(S.envelopeTau(:,b,:)),S.channels,labels, ...
            [S.bandNames{b} ' envelope']);
    end
    ax=nexttile;axis(ax,'off');
    text(ax,0,0.8,sprintf('Reference: %s',S.reference),'FontWeight','bold');
    text(ax,0,0.6,'NaN = no stable 1/e crossing','Interpreter','none');
    text(ax,0,0.4,'Raw tau is NOT oscillatory damping time');
    text(ax,0,0.2,'Envelope tau describes amplitude modulation');
end

function plotTauHeatmap(ax,A,channels,labels,heading)
    A=reshape(A,numel(channels),numel(labels));
    imagesc(ax,A,'AlphaData',double(isfinite(A)));
    set(ax,'Color',[.86 .86 .86]);
    xticks(ax,1:numel(labels)); xticklabels(ax,string(1:numel(labels)));
    yticks(ax,1:numel(channels)); yticklabels(ax,channels);
    xlabel(ax,'IOI #'); ylabel(ax,'Channel');
    title(ax,heading,'Interpreter','none');
    colorbar(ax); axis(ax,'tight');
    finite=A(isfinite(A));
    if ~isempty(finite)
        top=max(finite);
        if top<=0,top=1;end
        clim(ax,[0 top]);
    end
end
