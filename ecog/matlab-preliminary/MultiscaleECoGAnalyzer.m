classdef MultiscaleECoGAnalyzer < handle
    % Screen one ECoG channel under original and CAR referencing.
    % Input orientation: samples x channels, units arbitrary but consistent.
    % Requires Signal Processing Toolbox (spectrogram, hann).
    % C(t)    = number of bands above baseline percentile.
    % M(t)    = sum_{i<j} A_i(t) A_j(t) abs(log2(fc_i/fc_j)).
    % Mbar(t) = centered moving average of M(t), over SmoothSec seconds.
    properties
        Fs = 1000
        TargetChannel = 1
        GoodChannels = []       % Empty => use all channels. Set after QC.
        Percentile = 95        % Conservative baseline activation criterion.
        BaselineIntervals = []  % Seconds, [start end] per row; empty => full record.
        SmoothSec = 20
        HopSec = 0.25
        WindowSec = [4 2 0.5]  % STFT windows for low/mid/high frequencies
        SplitHz = [13 30]      % frequency groups: <13, 13-30, >=30 Hz
        Bands = [1 4; 4 8; 8 13; 13 30; 30 55; 65 120]     % delta, theta, alpha, beta, low-gamma, high-gamma 
        BandNames = {'delta','theta','alpha','beta','low gamma','high gamma'}
        LineFreq = 60          % Metadata only: notch preprocessing is not automatic.
    end

    methods
        function obj = MultiscaleECoGAnalyzer(fs, targetChannel)
            if nargin >= 1, obj.Fs = fs; end
            if nargin >= 2, obj.TargetChannel = targetChannel; end
        end

        function results = compute(obj, X)
            % X: [samples x channels]. X is never modified.
            validateattributes(X, {'numeric'}, {'2d','real','finite','nonempty'});
            [nSamples, nChannels] = size(X);
            assert(nChannels >= 2, 'CAR requires at least two recorded channels.');
            assert(obj.TargetChannel >= 1 && obj.TargetChannel <= nChannels && ...
                obj.TargetChannel == fix(obj.TargetChannel), 'Invalid target channel.');
            good = obj.GoodChannels;
            if isempty(good), good = 1:nChannels; end
            assert(all(good >= 1 & good <= nChannels & good == fix(good)), ...
                'GoodChannels must contain valid integer indices.');
            assert(numel(unique(good)) >= 2, 'At least two good channels required.');
            assert(all(obj.Bands(:,1) < obj.Bands(:,2)) && ...
                all(obj.Bands(:) > 0) && max(obj.Bands(:)) < obj.Fs/2, ...
                'Bands must be positive and below Nyquist.');
            assert(size(obj.Bands,1) == numel(obj.BandNames), 'Band names mismatch.');
            assert(obj.Percentile > 0 && obj.Percentile < 100, 'Percentile must be (0,100).');
            assert(obj.SmoothSec > 0 && obj.HopSec > 0, 'Invalid times.');
            assert(numel(obj.WindowSec) == 3 && all(obj.WindowSec > 0), 'Invalid windows.');
            assert(nSamples/obj.Fs > max(obj.WindowSec), 'Recording too short.');

            % The same acquisition reference is assumed for all good channels.
            xOrig = double(X(:, obj.TargetChannel));
            xCommon = mean(double(X(:, good)), 2);
            xCAR = xOrig - xCommon;
            times = (max(obj.WindowSec)/2 : obj.HopSec : ...
                     (nSamples-1)/obj.Fs-max(obj.WindowSec)/2)';
            assert(numel(times) >= 3, 'Insufficient time points.');
            baseMask = obj.makeBaselineMask(times);
            assert(nnz(baseMask) >= 10, 'At least 10 baseline time points needed.');

            results.original = obj.analyzeSignal(xOrig, times, baseMask);
            results.CAR = obj.analyzeSignal(xCAR, times, baseMask);
            results.t = times;
            results.targetChannel = obj.TargetChannel;
            results.goodChannels = good;
            results.baselineMask = baseMask;
            results.settings = struct('Percentile', obj.Percentile, ...
                'SmoothSec', obj.SmoothSec, 'HopSec', obj.HopSec, ...
                'WindowSec', obj.WindowSec, 'Bands', obj.Bands, ...
                'LineFreq', obj.LineFreq);
        end

        function plotSummary(obj, results)
            % Visualization: spectral band log-power, activation, C/M/Mbar.
            labels = fieldnames(results);
            labels = labels(ismember(labels, {'original','CAR'}));
            figure('Color','w','Name','ECoG multiscale screening', ...
                   'Position',[80 80 1250 790]);
            tiledlayout(3,2,'TileSpacing','compact','Padding','compact');
            for j = 1:2
                if j == 1, key = 'original'; else, key = 'CAR'; end
                r = results.(key); t = results.t;
                nexttile(j);
                imagesc(t, 1:numel(obj.BandNames), r.logPower');
                set(gca,'YDir','normal','YTick',1:numel(obj.BandNames), ...
                    'YTickLabel',obj.BandNames);
                ylabel('Band'); title([key ': log10 band power']); colorbar;
                nexttile(j+2);
                imagesc(t, 1:numel(obj.BandNames), double(r.active'));
                set(gca,'YDir','normal','YTick',1:numel(obj.BandNames), ...
                    'YTickLabel',obj.BandNames); caxis([0 1]);
                ylabel('Band'); title([key ': activated bands (95th or configured percentile)']);
                nexttile(j+4);
                yyaxis left;
                stairs(t,r.C,'LineWidth',0.7); ylabel('C (active bands)');
                ylim([0 size(obj.Bands,1)+0.5]);
                yyaxis right;
                plot(t,r.M,'Color',[0.75 0.75 0.75]); hold on;
                plot(t,r.Mbar,'LineWidth',1.8); hold off;
                ylabel('M and Mbar'); xlabel('Time (s)');
                legend('M','Mbar','Location','best');
                title([key ': multiscale scores']);
            end
            sgtitle(sprintf('Channel %d | threshold p%d | smooth %.1f s', ...
                obj.TargetChannel, round(obj.Percentile), obj.SmoothSec));
        end
    end
    
    methods (Access=private)
        function q = columnPercentiles(~, X, pct)
            % Linear-interpolated empirical percentile, no Statistics Toolbox.
            S = sort(X,1);
            n = size(S,1);
            h = 1 + (n-1)*pct/100;
            lo = floor(h); hi = ceil(h);
            q = S(lo,:) + (h-lo)*(S(hi,:)-S(lo,:));
        end

        function mask = makeBaselineMask(obj, t)
            if isempty(obj.BaselineIntervals)
                mask = true(size(t));
            else
                assert(size(obj.BaselineIntervals,2)==2 && ...
                    all(obj.BaselineIntervals(:,2)>obj.BaselineIntervals(:,1)), ...
                    'BaselineIntervals must be [start end] rows.');
                mask = false(size(t));
                for i = 1:size(obj.BaselineIntervals,1)
                    mask = mask | (t >= obj.BaselineIntervals(i,1) & ...
                                   t <= obj.BaselineIntervals(i,2));
                end
            end
        end

        function r = analyzeSignal(obj, x, tGrid, baseMask)
            nBands = size(obj.Bands,1);
            power = zeros(numel(tGrid), nBands);
            % Three resolutions: compute PSD for one frequency group at a time.
            for group = 1:3
                switch group
                    case 1, idx = find(obj.Bands(:,2) <= obj.SplitHz(1));
                    case 2, idx = find(obj.Bands(:,1) >= obj.SplitHz(1) & ...
                                      obj.Bands(:,2) <= obj.SplitHz(2));
                    case 3, idx = find(obj.Bands(:,1) >= obj.SplitHz(2));
                end
                if isempty(idx), continue; end
                win = max(8, round(obj.WindowSec(group)*obj.Fs));
                hop = max(1, round(obj.HopSec*obj.Fs));
                overlap = max(0, win-hop);
                nfft = 2^nextpow2(max(win, ceil(2*obj.Fs)));
                [~, f, t, psd] = spectrogram(x,hann(win,'periodic'),overlap, ...
                                             nfft,obj.Fs,'psd');
                for k = reshape(idx,1,[])
                    fMask = f >= obj.Bands(k,1) & f < obj.Bands(k,2);
                    assert(nnz(fMask)>=2, 'Insufficient frequency bins in band %d.', k);
                    bandP = trapz(f(fMask),psd(fMask,:),1);
                    power(:,k) = interp1(t,bandP,tGrid,'linear');
                end
            end
            assert(all(isfinite(power(:))), 'Invalid/interpolated power values.');
            logPower = log10(max(power,realmin('double')));
            thresholds = obj.columnPercentiles(logPower(baseMask,:),obj.Percentile);
            active = logPower > thresholds;
            C = sum(active,2);
            fc = sqrt(prod(obj.Bands,2));  % geometric band centers
            weights = abs(log2(fc(:)./fc(:)'));
            weights = triu(weights,1);
            M = sum((double(active)*weights).*double(active),2);
            % Centered moving mean. Half-window edge estimates use fewer bins.
            Mbar = movmean(M,max(1,round(obj.SmoothSec/obj.HopSec)),'Endpoints','shrink');
            r = struct('power',power,'logPower',logPower,'threshold',thresholds,...
                'active',active,'C',C,'M',M,'Mbar',Mbar,'fc',fc);
        end
    end
end
