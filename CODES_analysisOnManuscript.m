%% What Makes Co-Speech Gesture Memorable?
% *Analysis code for:* Xiaohan (Hannah) Guo, Susan Goldin-Meadow, & Wilma
% Bainbridge. "What Makes Co-Speech Gesture Memorable?". Psychonomic Bulletin
% & Review (2027).
%
% *Author:* Xiaohan (Hannah) Guo, 7/2026
% Note: Used AI to help with code organization and commenting; Pasted texts
% from the manuscript for result interpretation.
%
% This script reproduces all statistical analyses and figures reported in
% the Results section of the paper. It proceeds in five main parts, each
% corresponding to a paper subsection:
%
% # *Between-condition memorability analysis* -- split-half reliability
% and cross-condition correlations of hit rate (HR) for audiovisual (AV),
% visual-only (V), and audio-only (A) stimuli.
% # *Manual-coded semantic features* -- how the number/type of gesture and
% speech "strategies" (ways of conveying quantity information) relate to
% memorability.
% # *MediaPipe visual-form features* -- how automatically extracted
% kinematic features of the gesturing hands (scale, distance, speed,
% acceleration, direction, etc.) relate to memorability.
% # *Crowdsourced rated features* -- how subjective ratings (beauty,
% size, difficulty, typicality, familiarity, understandability) relate to
% memorability.
%
% *Required data files* (expected in the current working directory):
%
% * |data_av.mat| -- trial-level and stimulus-level data for the
% audiovisual memory-test condition (variables |data|, |stim_data|).
% * |data_v.mat| -- same, for the visual-only condition.
% * |data_a.mat| -- same, for the audio-only condition.
% * |data_coding.mat| -- manually coded semantic (gesture/speech
% strategy) features per stimulus (variable |data_cd|).
% * |data_mediapipe.mat| -- MediaPipe-derived kinematic features per
% stimulus (variable |data2|).
% * |data_rating_v.mat| -- crowdsourced subjective ratings collected on
% the visual-only stimuli (variable |ratingdata_avg|). Swap in
% |data_rating_av.mat| to instead use ratings collected on the
% audiovisual stimuli (see commented line below).
%
% *Requirements:* MATLAB Statistics and Machine Learning Toolbox (for
% |fitglme|, |stepwiselm|, |lasso|, |corr|, |corrplot|, |coefTest|).
%
% *Output:* Console-printed statistics (correlations, regression tables,
% model fit) matching the paper's Results section, plus the scatterplot
% figures corresponding to Figures 3 and 4.

clear all; close all;

%% Load data
% Each |load| below reads in a MATLAB data file containing either raw
% trial-level responses (|data|), stimulus-level aggregates (|stim_data|),
% manually coded features, MediaPipe kinematic features, or crowdsourced
% ratings, all indexed by the same 360 stimuli (20 actors x 18 stimuli).
data_av = load('data_av.mat'); % audiovisual hr
data_v = load('data_v.mat'); % visual-only hr
data_a = load('data_a.mat'); % audio-only hr
data_cd = load('data_coding.mat'); % manual coding data
data_mp = load('data_mediapipe.mat'); % mediapipe data
data_rt = load('data_rating_v.mat'); % crowdsourced rating data
% switch to crowdsourced rating experiment using audiovisual stimuli:
% data_rt = load('data_rating_av.mat');

%% Run this to remove participants who have old-response bias 
% It removes participants whose number of false alarms is greater than or equal to their number of hits,
% then rebuilds the stimulus-level structs (hr, far, ...) from the retained
% participants only. Because it overwrites data_av.data / data_av.stim_data
% (and the v/a equivalents) in place, every downstream section of the
% original script -- split-half reliability, between-condition correlations,
% the regressions, the residual analysis, the coding / MediaPipe / rating
% models -- reruns unchanged on the filtered sample.
%
% Requires exclude_old_bias.m and build_stim_data.m on the MATLAB path.

% EXCLUSION_MODE = 'participant';   % 'participant' (drop the whole subject)
%                                   % 'block'       (drop only the biased
%                                   %                18-trial block; a subject
%                                   %                is dropped only if both
%                                   %                blocks fail)
% 
% conds     = {'av','v','a'};
% allDataIn = {data_av, data_v, data_a};
% exclusion_summary = table('Size',[0 7], ...
%     'VariableTypes', {'string','double','double','double','double','double','double'}, ...
%     'VariableNames', {'condition','nBefore','nExcluded','nAfter','pctExcluded','meanHR','meanFAR'});
% 
% for k = 1:numel(conds)
% 
%     d = allDataIn{k};
% 
%     [d.data, info] = exclude_old_bias(d.data, EXCLUSION_MODE);
%     d.stim_data    = build_stim_data(d.data);
% 
%     allDataIn{k} = d;
% 
%     hr_k  = [d.stim_data.hr];
%     far_k = [d.stim_data.far];
% 
%     fprintf('\n--- Old-bias exclusion (condition: %s, mode: %s) ---\n', conds{k}, EXCLUSION_MODE);
%     fprintf('participants before : %d\n', info.nBefore);
%     fprintf('participants removed: %d (%.1f%%)\n', info.nExcluded, 100*info.nExcluded/info.nBefore);
%     fprintf('participants kept   : %d\n', info.nAfter);
%     if strcmpi(EXCLUSION_MODE,'block')
%         fprintf('blocks de-accepted  : %d\n', info.nBlocksDropped);
%     end
%     fprintf('mean HR  = %.4f (SD = %.4f)\n', mean(hr_k,'omitnan'),  std(hr_k,'omitnan'));
%     fprintf('mean FAR = %.4f (SD = %.4f)\n', mean(far_k,'omitnan'), std(far_k,'omitnan'));
%     fprintf('stimuli with no valid HR: %d\n', sum(isnan(hr_k)));
%     fprintf('min trials contributing to a stimulus HR: %d\n', ...
%         min([d.stim_data.hits] + [d.stim_data.misses]));
% 
%     exclusion_summary = [exclusion_summary; ...
%         {string(conds{k}), info.nBefore, info.nExcluded, info.nAfter, ...
%          100*info.nExcluded/info.nBefore, mean(hr_k,'omitnan'), mean(far_k,'omitnan')}]; %#ok<AGROW>
% end
% 
% data_av = allDataIn{1};
% data_v  = allDataIn{2};
% data_a  = allDataIn{3};
% 
% disp(' ');
% disp('--- Exclusion summary ---');
% disp(exclusion_summary);
% 
% clear allDataIn conds d hr_k far_k info k

%% Process data
% Extract hit rate (HR), coding, MediaPipe, and rating tables for each
% condition, and prepare the logit-transformed HR used later as the
% dependent variable in the regression models.

% extract HR for each condition
Tstimdata_av = struct2table(data_av.stim_data); hr_av = Tstimdata_av.hr;
Tstimdata_v  = struct2table(data_v.stim_data);  hr_v  = Tstimdata_v.hr;
Tstimdata_a  = struct2table(data_a.stim_data);  hr_a  = Tstimdata_a.hr;

% Logit-transform HR for each condition so that the regression models
% below (which assume normally distributed, unbounded residuals) are not
% violated by HR's natural [0,1] bound. Any HR of exactly 0 or 1 is
% nudged slightly inward (to 0.0001 / 0.9999) first, since the logit is
% undefined at the boundaries.
if any(hr_av == 1)
    hr_av(hr_av == 1) = 0.9999;
elseif any(hr_av == 0)
    hr_av(hr_av == 0) = 0.0001;
end
if any(hr_v == 1)
    hr_v(hr_v == 1) = 0.9999;
elseif any(hr_v == 0)
    hr_v(hr_v == 0) = 0.0001;
end
if any(hr_a == 1)
    hr_a(hr_a == 1) = 0.9999;
elseif any(hr_a == 0)
    hr_a(hr_a == 0) = 0.0001;
end
hr_av_logit = array2table(log(hr_av./(1-hr_av))); hr_av_logit.Properties.VariableNames = {'hr_av_logit'};
hr_v_logit = array2table(log(hr_v./(1-hr_v))); hr_v_logit.Properties.VariableNames = {'hr_v_logit'};
hr_a_logit = array2table(log(hr_a./(1-hr_a))); hr_a_logit.Properties.VariableNames = {'hr_a_logit'};

% extract manually coded semantic (gesture/speech strategy) features
Tstimdata_cd = data_cd.data_cd;

% extract MediaPipe-derived kinematic features
Tstimdata_mp = struct2table(data_mp.data2);

% extract crowdsourced rating data
Tstimdata_rt = struct2table(data_rt.ratingdata_avg);
% the rating study collected "atypicality" ratings (higher = more
% atypical); reverse-score to "typicality" (higher = more typical) so
% that all rated dimensions point in a consistent, intuitive direction
Tstimdata_rt.atypical = 10 - Tstimdata_rt.atypical;
Tstimdata_rt = renamevars(Tstimdata_rt, 'atypical', 'typical');





%% BETWEEN-CONDITION ANALYSES OF THE MEMORY TEST (MEMORABILITY OF MULTIMODAL STIMULI) 
%% III. Results A. Split-half reliability of HR (and Supplemental Results 1A)
% For each condition (AV, V, A), this loop estimates the split-half
% reliability of stimulus-level hit rate (HR) and false-alarm rate (FAR).
% On each of 1000 iterations, participants are randomly split into two
% halves, HR/FAR is recomputed per stimulus within each half, and the
% Spearman correlation between the two halves' HR (or FAR) rankings is
% computed. That correlation is corrected with the Spearman-Brown formula
% to estimate the reliability of the full sample, and its significance is
% assessed by comparing it to a null distribution built from randomly
% (rather than rank-matched) paired halves.
allData = {data_av, data_v, data_a};
allConditions = {'av','v','a'};

% store per-condition summary results
summary_hr = struct('condition',{},'sbr',{},'p',{},'meanHR',{},'sdHR',{});
summary_far = struct('condition',{},'sbr',{},'p',{},'meanFAR',{},'sdFAR',{});

cons = struct();

for condIdx = 1:length(allConditions)

    data = allData{condIdx};
    condition = allConditions{condIdx};

    psdata = data.data;
    stimdata = data.stim_data;

    Tpsdata = struct2table(data.data);
    Tstimdata = struct2table(data.stim_data);

    HIT = 1;
    MISS = 2;
    FA = 3;
    CR = 4;

    iterations = 1000;

    % reset accumulators for this condition
    clear hr1 hr2 hr3 far1 far2 far3 rank_corr_hr rank_corr_p_hr rand_corr_hr rand_corr_p_hr
    clear rank_corr_far rank_corr_p_far rand_corr_far rand_corr_p_far

    for it = 1:iterations

        % randomly split participants into two halves for this iteration
        randlist = randperm(length(psdata));
        firsthalf = randlist(1:floor(length(psdata)/2));
        secondhalf = randlist(floor(length(psdata)/2)+1:end);

        % Rebuild a per-stimulus response-count struct ("stim_data") from
        % scratch using only the first-half participants, then repeat the
        % identical procedure below for the second-half participants.
        % (Logic adapted from data_cleaning.m, the original preprocessing
        % script used to build data_av.mat / data_v.mat / data_a.mat.)
        %
        % first half
        ps_data = psdata(firsthalf);

        fields = { 'stimid', 'actorid', 'segmentid', 'psid', ...
        'anstype', 'hits', 'misses', 'falsealarms', 'correctrejections', 'hr', 'mr', 'far', 'crr',...
        'responsetime', 'rt_hits', 'rt_misses', 'rt_fa', 'rt_cr', 'avg_rt', 'avg_rt_hits', 'avg_rt_misses', 'avg_rt_fa', 'avg_rt_cr', 'corr_recognition'};
        c = cell(length(fields),1);
        stim_data = cell2struct(c,fields);

        for i = 1:(18*20)
            stim_data(i).stimid = i;
        end

        % go thru "ps_data" and add things to "stim_data"
        for i = 1:length(ps_data) % for each ps
            % handle id whether stored as numeric or char/string
            if isnumeric(ps_data(i).id)
                ps_id_val = ps_data(i).id;
            else
                ps_id_val = str2double(ps_data(i).id);
            end

            % for actor1, record the 18 test answer type
            if ps_data(i).accept1 == 1
                actorid = ps_data(i).actorid1;
                for j = 1:18
                    segmentid = ps_data(i).tesstim1(j);
                    stimid = 18 * (actorid-1) + segmentid; % get the stimulus index -- there are 18 * 20 stimuli in total (20 actors, each associated with 18 segments)
                    stim_data(stimid).actorid = [stim_data(stimid).actorid, actorid];
                    stim_data(stimid).segmentid = [stim_data(stimid).segmentid, segmentid];
                    stim_data(stimid).psid = [stim_data(stimid).psid, ps_id_val];
                    stim_data(stimid).anstype = [stim_data(stimid).anstype, ps_data(i).answertype1(j)];
                    end
            end

            % do the same for actor 2 (block 2) for the current ps
            if ps_data(i).accept2 == 1
                actorid = ps_data(i).actorid2;
                for j = 1:18
                    segmentid = ps_data(i).tesstim2(j);
                    stimid = 18 * (actorid-1) + segmentid;
                    stim_data(stimid).actorid = [stim_data(stimid).actorid, actorid];
                    stim_data(stimid).segmentid = [stim_data(stimid).segmentid, segmentid];
                    stim_data(stimid).psid = [stim_data(stimid).psid, ps_id_val];
                    stim_data(stimid).anstype = [stim_data(stimid).anstype, ps_data(i).answertype2(j)];
                end
            end
        end

        % count the number of hr, far, miss, cr for each stimuli
        for i = 1:length(stim_data)
            stim_data(i).hits = sum(stim_data(i).anstype == HIT);
            stim_data(i).misses = sum(stim_data(i).anstype == MISS);
            stim_data(i).falsealarms = sum(stim_data(i).anstype == FA);
            stim_data(i).correctrejections = sum(stim_data(i).anstype == CR);

            stim_data(i).hr = stim_data(i).hits / (stim_data(i).hits + stim_data(i).misses);
            stim_data(i).ms = stim_data(i).misses / (stim_data(i).hits + stim_data(i).misses);
            stim_data(i).far = stim_data(i).falsealarms / (stim_data(i).falsealarms + stim_data(i).correctrejections);
            stim_data(i).crr = stim_data(i).correctrejections / (stim_data(i).falsealarms + stim_data(i).correctrejections);
        end

        % record the hr and far used for consistency analysis
        for i = 1:(20*18)
            hr1(it,i) = stim_data(i).hr;
            far1(it,i) = stim_data(i).far;
        end


        % repeat the same per-stimulus struct rebuild for the second half
        %
        % second half
        ps_data = psdata(secondhalf);

        fields = { 'stimid', 'actorid', 'segmentid', 'psid', ...
        'anstype', 'hits', 'misses', 'falsealarms', 'correctrejections', 'hr', 'mr', 'far', 'crr',...
        'responsetime', 'rt_hits', 'rt_misses', 'rt_fa', 'rt_cr', 'avg_rt', 'avg_rt_hits', 'avg_rt_misses', 'avg_rt_fa', 'avg_rt_cr', 'corr_recognition'};
        c = cell(length(fields),1);
        stim_data = cell2struct(c,fields);

        for i = 1:(18*20)
            stim_data(i).stimid = i;
        end

        % go thru "ps_data" and add things to "stim_data"
        for i = 1:length(ps_data) % for each ps
            % handle id whether stored as numeric or char/string
            if isnumeric(ps_data(i).id)
                ps_id_val = ps_data(i).id;
            else
                ps_id_val = str2double(ps_data(i).id);
            end

            % for actor1, record the 18 test answer type
            if ps_data(i).accept1 == 1
                actorid = ps_data(i).actorid1;
                for j = 1:18
                    segmentid = ps_data(i).tesstim1(j);
                    stimid = 18 * (actorid-1) + segmentid; % get the stimulus index -- there are 18 * 20 stimuli in total (20 actors, each associated with 18 segments)
                    stim_data(stimid).actorid = [stim_data(stimid).actorid, actorid];
                    stim_data(stimid).segmentid = [stim_data(stimid).segmentid, segmentid];
                    stim_data(stimid).psid = [stim_data(stimid).psid, ps_id_val];
                    stim_data(stimid).anstype = [stim_data(stimid).anstype, ps_data(i).answertype1(j)];
                 end
            end

            % do the same for actor 2 (block 2) for the current ps
            if ps_data(i).accept2 == 1
                actorid = ps_data(i).actorid2;
                for j = 1:18
                    segmentid = ps_data(i).tesstim2(j);
                    stimid = 18 * (actorid-1) + segmentid;
                    stim_data(stimid).actorid = [stim_data(stimid).actorid, actorid];
                    stim_data(stimid).segmentid = [stim_data(stimid).segmentid, segmentid];
                    stim_data(stimid).psid = [stim_data(stimid).psid, ps_id_val];
                    stim_data(stimid).anstype = [stim_data(stimid).anstype, ps_data(i).answertype2(j)];
                end
            end
        end

        % count the number of hr, far, miss, cr for each stimuli
        for i = 1:length(stim_data)
            stim_data(i).hits = sum(stim_data(i).anstype == HIT);
            stim_data(i).misses = sum(stim_data(i).anstype == MISS);
            stim_data(i).falsealarms = sum(stim_data(i).anstype == FA);
            stim_data(i).correctrejections = sum(stim_data(i).anstype == CR);

            stim_data(i).hr = stim_data(i).hits / (stim_data(i).hits + stim_data(i).misses);
            stim_data(i).ms = stim_data(i).misses / (stim_data(i).hits + stim_data(i).misses);
            stim_data(i).far = stim_data(i).falsealarms / (stim_data(i).falsealarms + stim_data(i).correctrejections);
            stim_data(i).crr = stim_data(i).correctrejections / (stim_data(i).falsealarms + stim_data(i).correctrejections);
        end

        % record the hr and far used for consistency analysis
        for i = 1:(20*18)
            hr2(it,i) = stim_data(i).hr;
            far2(it,i) = stim_data(i).far;
        end


        % Compute two comparison correlations for this iteration:
        % (1) rank_corr = correlation between the two rank-matched halves
        %     (the actual split-half reliability estimate for this
        %     iteration), and (2) rand_corr = correlation between the
        %     first half and a randomly shuffled version of the second
        %     half, which serves as a null/baseline for significance
        %     testing below.
        %
        % resort hrs
        [hr1(it,:),ind] = sort(hr1(it,:),'descend'); % resort hr1 from high to low
        bloop = hr2(it,:);
        hr2(it,:) = bloop(ind); % resort hr2 based on image rank of resorted first half
        hr3(it,:) = bloop(randperm(length(bloop))); % get a random sorting

        % get correlation
        [c,p] = corr(hr1(it,:)',hr2(it,:)','type','Spearman','rows','complete');
        rank_corr_hr(it) = c;
        rank_corr_p_hr(it) = p;
        [c,p] = corr(hr1(it,:)',hr3(it,:)','type','Spearman','rows','complete');
        rand_corr_hr(it) = c;
        rand_corr_p_hr(it) = p;

        % do the same thing for far
        % resort far
        [far1(it,:),ind] = sort(far1(it,:),'descend'); % resort hr1 from high to low
        bloop = far1(it,:);
        far2(it,:) = bloop(ind); % resort hr2 based on image rank of resorted first half
        far3(it,:) = bloop(randperm(length(bloop))); % get a random sorting

        % get correlation
        [c,p] = corr(far1(it,:)',far2(it,:)','type','Spearman','rows','complete');
        rank_corr_far(it) = c;
        rank_corr_p_far(it) = p;
        [c,p] = corr(far1(it,:)',far3(it,:)','type','Spearman','rows','complete');
        rand_corr_far(it) = c;
        rand_corr_p_far(it) = p;
    end

    % Consistency (split-half reliability) analysis for HR: average the
    % rank-matched correlation across all 1000 iterations, apply the
    % Spearman-Brown correction (which estimates the reliability of the
    % full, un-split sample from a half-sample correlation), and get a
    % permutation-based p-value by comparing the observed correlation to
    % the distribution of correlations from randomly shuffled halves.
    r = mean(rank_corr_hr,'omitnan');
    sbr = 2*r / (1+r); % Spearman-Brown corrected rho
    p = ((sum(abs(rand_corr_hr) > abs(mean(rank_corr_hr,'omitnan')))) + 1) / (iterations + 1);

    % Now take the average and plot
    meanhr1 = nanmean(hr1);
    meanhr2 = nanmean(hr2);
    meanhr3 = nanmean(hr3);

    % print HR results to terminal
    fprintf('\n--- HR consistency results (condition: %s) ---\n', condition);
    fprintf('Spearman-Brown corrected r = %.4f\n', sbr);
    fprintf('p = %.4f\n', p);
    fprintf('mean HR = %.4f\n', mean(Tstimdata.hr));
    fprintf('SD HR = %.4f\n', std(Tstimdata.hr));

    summary_hr(condIdx).condition = condition;
    summary_hr(condIdx).sbr = sbr;
    summary_hr(condIdx).p = p;
    summary_hr(condIdx).meanHR = mean(Tstimdata.hr);
    summary_hr(condIdx).sdHR = std(Tstimdata.hr);

    cons.(condition).intact  = rank_corr_hr(:);   % 1000 x 1, rank-matched halves
    cons.(condition).shuffled = rand_corr_hr(:);  % 1000 x 1, shuffled null
    cons.(condition).sbr     = sbr;               % Spearman-Brown corrected r
    cons.(condition).p       = p;                 % permutation p

    cons.(condition).meanhr1 = meanhr1;
    cons.(condition).meanhr2 = meanhr2;
    cons.(condition).meanhr3 = meanhr3;


    % do the same thing for far
    r = mean(rank_corr_far,'omitnan');
    sbr = 2*r / (1+r); % Spearman-Brown corrected rho
    p = ((sum(abs(rand_corr_far) > abs(mean(rank_corr_far,'omitnan')))) + 1) / (iterations + 1);

    meanfar1 = nanmean(far1);
    meanfar2 = nanmean(far2);
    meanfar3 = nanmean(far3);

    % print FAR results to terminal
    fprintf('\n--- FAR consistency results (condition: %s) ---\n', condition);
    fprintf('Spearman-Brown corrected r = %.4f\n', sbr);
    fprintf('p = %.4f\n', p);
    fprintf('mean FAR = %.4f\n', mean(Tstimdata.far));
    fprintf('SD FAR = %.4f\n', std(Tstimdata.far));

    summary_far(condIdx).condition = condition;
    summary_far(condIdx).sbr = sbr;
    summary_far(condIdx).p = p;
    summary_far(condIdx).meanFAR = mean(Tstimdata.far);
    summary_far(condIdx).sdFAR = std(Tstimdata.far);
end

% Interpretation: Split-half reliability was significant for all three
% conditions (visual-only: M HR = .60, SD = .12; audio-only: M = .72,
% SD = .12; audiovisual: M = .69, SD = .12) -- visual-only rho = .49,
% audio-only rho = .67, audiovisual rho = .59 (Spearman-Brown corrected,
% all p < .001. Participants were consistent in which stimuli they
% remembered and which they forgot, whether gesture was presented alone,
% speech was presented alone, or the two were presented together. This
% is the first evidence that multimodal (gesture+speech) stimuli show a
% memorability effect -- certain gestures are reliably better remembered
% than others across people, independent of viewers' prior experience.

%% III. Results B. (1) (Figure 4) Spearman correlation scatterplots of HR between conditions
% Tests whether stimulus-level HR is correlated across the three
% presentation conditions (AV, V, A), i.e., whether the same stimuli tend
% to be memorable regardless of modality. Produces the three-panel
% scatterplot shown in Figure 3, with a linear fit line and rho/p
% annotation in each panel.

% Spearman correlations
[rho_av_v, p_av_v] = corr(hr_v, hr_av, 'Type', 'Spearman');   % (A) AV vs Visual-only
[rho_av_a, p_av_a] = corr(hr_a, hr_av, 'Type', 'Spearman');   % (B) AV vs Audio-only
[rho_a_v,  p_a_v ] = corr(hr_v, hr_a,  'Type', 'Spearman');   % (C) Audio-only vs Visual-only

fprintf('AV vs V: rho = %.2f, p = %.4f\n', rho_av_v, p_av_v);
fprintf('AV vs A: rho = %.2f, p = %.4f\n', rho_av_a, p_av_a);
fprintf('A  vs V: rho = %.2f, p = %.4f\n', rho_a_v,  p_a_v);

% plot
figure;

subplot(1,3,1);
scatter(hr_v, hr_av, 'filled'); hold on;
p1 = polyfit(hr_v, hr_av, 1);
xfit = linspace(min(hr_v), max(hr_v), 100);
plot(xfit, polyval(p1, xfit), 'r-', 'LineWidth', 1.5);
xlabel('Visual-Only HR'); ylabel('Audiovisual HR'); title('AV vs V');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_av_v, p_av_v), ...
    'Units','normalized','VerticalAlignment','top');

subplot(1,3,2);
scatter(hr_a, hr_av, 'filled'); hold on;
p2 = polyfit(hr_a, hr_av, 1);
xfit = linspace(min(hr_a), max(hr_a), 100);
plot(xfit, polyval(p2, xfit), 'r-', 'LineWidth', 1.5);
xlabel('Audio-Only HR'); ylabel('Audiovisual HR'); title('AV vs A');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_av_a, p_av_a), ...
    'Units','normalized','VerticalAlignment','top');

subplot(1,3,3);
scatter(hr_v, hr_a, 'filled'); hold on;
p3 = polyfit(hr_v, hr_a, 1);
xfit = linspace(min(hr_v), max(hr_v), 100);
plot(xfit, polyval(p3, xfit), 'r-', 'LineWidth', 1.5);
xlabel('Visual-Only HR'); ylabel('Audio-Only HR'); title('A vs V');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_a_v, p_a_v), ...
    'Units','normalized','VerticalAlignment','top');

% Interpretation: Audiovisual HR was correlated with both visual-only HR
% (rho = .11, p = .04) and, much more strongly, with audio-only HR
% (rho = .60, p < .001). Visual-only and audio-only HR were themselves uncorrelated
% (p > .05). This suggests audiovisual (gesture+speech) memorability is
% driven primarily by its speech component, and that gesture and speech
% contribute separate, non-redundant sources of memorability information.

%% III. Results B. (2) Linear regression: AV_HR ~ V_HR + A_HR + V_HR:A_HR
% Tests whether audiovisual memorability is explained by an additive
% combination of visual-only and audio-only memorability, or whether the
% two modalities interact (i.e., whether the visual contribution to AV
% memorability depends on the level of audio-only memorability, and vice
% versa). All HR variables are logit-transformed (see "Process data"
% above).
tbl = [hr_av_logit,hr_v_logit,hr_a_logit];
lme = fitglme(tbl,['hr_av_logit ~ hr_v_logit + hr_a_logit + (hr_v_logit : hr_a_logit)']);disp(lme);sprintf('Adjusted R^2 = %.4f', lme.Rsquared.Adjusted)

% Interpretation: The model fit the data well (adjusted R^2 = .39,
% p < .001, AIC = 531). Audio-only HR was a significant predictor of
% audiovisual HR (beta = .51, p < .001), but visual-only HR alone was not (p > .05).
% The V_HR:A_HR interaction was significant (beta = .13, p = .05),
% indicating that gesture's contribution to audiovisual memory depends
% on how memorable its accompanying speech is.

%% III. Results B. (3) (Figure 5) Spearman correlation scatterplots of visual-only HR versus audiovisual HR at different levels of audio-only HR
% Visualizes the V_HR:A_HR interaction from the regression above by
% splitting stimuli into three equal-sized bins of audio-only HR (low,
% mid, high) and, within each bin, plotting the V_HR-vs-AV_HR
% relationship separately. If the visual/audiovisual relationship
% strengthens or weakens across bins, that reflects the interaction.

% even split stimuli into 3 bulks (with low, mid, and high A_HR)
[B, ind] = sort(hr_a, 'ascend');
ind_al = ind(1:120); % _al indicates stimuli with low A_HR
ind_am = ind(121:240); % _am indicates stimuli with medium A_HR
ind_ah = ind(241:360); % _ah indicates stimuli with high A_HR

% for stimuli in each bulk, get the HR for each condition
hr_av_al = hr_av(ind_al);
hr_av_am = hr_av(ind_am);
hr_av_ah = hr_av(ind_ah);

hr_v_al = hr_v(ind_al);
hr_v_am = hr_v(ind_am);
hr_v_ah = hr_v(ind_ah);

hr_a_al = hr_a(ind_al);
hr_a_am = hr_a(ind_am);
hr_a_ah = hr_a(ind_ah);

% mean and SD for each of the 9 variables
vars = {'hr_av_al','hr_av_am','hr_av_ah', ...
        'hr_v_al','hr_v_am','hr_v_ah', ...
        'hr_a_al','hr_a_am','hr_a_ah'};

fprintf('%-10s %10s %10s\n', 'Variable', 'Mean', 'SD');
for i = 1:numel(vars)
    v = eval(vars{i});
    fprintf('%-10s %10.4f %10.4f\n', vars{i}, mean(v), std(v));
end

% Spearman correlations
[rho_al, p_al] = corr(hr_av_al, hr_v_al, 'Type', 'Spearman');
[rho_am, p_am] = corr(hr_av_am, hr_v_am, 'Type', 'Spearman');
[rho_ah, p_ah] = corr(hr_av_ah, hr_v_ah, 'Type', 'Spearman');

% plot
figure;

subplot(1,3,1);
scatter(hr_v_al, hr_av_al, 'filled'); hold on;
p1 = polyfit(hr_v_al, hr_av_al, 1);
xfit = linspace(min(hr_v_al), max(hr_v_al), 100);
plot(xfit, polyval(p1, xfit), 'r-', 'LineWidth', 1.5);
xlabel('V HR'); ylabel('AV HR'); title('Low A HR');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_al, p_al), ...
    'Units','normalized','VerticalAlignment','top');

subplot(1,3,2);
scatter(hr_v_am, hr_av_am, 'filled'); hold on;
p2 = polyfit(hr_v_am, hr_av_am, 1);
xfit = linspace(min(hr_v_am), max(hr_v_am), 100);
plot(xfit, polyval(p2, xfit), 'r-', 'LineWidth', 1.5);
xlabel('V HR'); ylabel('AV HR'); title('Mid A HR');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_am, p_am), ...
    'Units','normalized','VerticalAlignment','top');

subplot(1,3,3);
scatter(hr_v_ah, hr_av_ah, 'filled'); hold on;
p3 = polyfit(hr_v_ah, hr_av_ah, 1);
xfit = linspace(min(hr_v_ah), max(hr_v_ah), 100);
plot(xfit, polyval(p3, xfit), 'r-', 'LineWidth', 1.5);
xlabel('V HR'); ylabel('AV HR'); title('High A HR');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_ah, p_ah), ...
    'Units','normalized','VerticalAlignment','top');

% Interpretation: Visual-only HR correlated with audiovisual HR only in
% the high audio-only HR tertile (rho = .23, p = .01), not in the low or
% medium tertiles (both p > .05). Gesture's (visual) contribution to
% audiovisual memorability only shows up when its accompanying speech is
% itself highly memorable -- speech gates how much gesture information
% is retained in the combined stimulus.

%% III. Results B. (4) Split-Half Reliability of AV_HR Residuals Not Accounted for By A_HR and V_HR
% Results B.(2)-(3) show that audiovisual memorability is not fully
% explained by an additive combination of audio-only and visual-only
% memorability -- there is a V_HR:A_HR interaction, and the visual
% contribution to AV_HR only emerges among stimuli with highly memorable
% speech (the "top-120" high-A_HR subset from Results B.3). This section
% asks a follow-up reliability question: is the *leftover* variance in
% AV_HR -- the part not predicted by A_HR and V_HR (i.e., the residuals
% of AV_HR ~ A_HR + V_HR) -- consistently remembered across individuals,
% or is it just noise? A stimulus-specific residual that is
% reliable across independent groups of participants would suggest that 
% the processing of audiovisual stimuli is more than the simple
% addition of the processing its parts (audio-only and visual-only stimuli).
%
% The analysis is run twice: once across all 360 stimuli, and once
% restricted to the same top-120 high-A_HR stimuli used in Results B.(3),
% to check whether any residual reliability is concentrated in that
% subset (which would reinforce the interaction finding) or is present
% throughout the full stimulus set.
 
% select top-120 stimuli by audio-only HR (based on raw HR, before the
% logit-clamping below, matching the original top-120 selection procedure)
[~, ind_sort_a] = sort(hr_a, 'ascend');
ind_ah          = ind_sort_a(241:360);   % top-120 stimulus indices (1-based, out of 360)
 
% Raw participant-level data (used in the split-half consistency loop below)
raw_av = data_av.data;
raw_v  = data_v.data;
raw_a  = data_a.data;
 
HIT  = 1;
MISS = 2;
FA   = 3;
CR   = 4;
 
NUM_STIM     = 20 * 18;        % 360 total stimuli
NUM_STIM_SUB = length(ind_ah); % 120 — top subset by audio HR
iterations   = 1000;
 
% Pre-allocate results — 360 analysis
half1_av_hr_360   = nan(iterations, NUM_STIM);
half1_v_hr_360    = nan(iterations, NUM_STIM);
half1_a_hr_360    = nan(iterations, NUM_STIM);
half2_av_hr_360   = nan(iterations, NUM_STIM);
half2_v_hr_360    = nan(iterations, NUM_STIM);
half2_a_hr_360    = nan(iterations, NUM_STIM);
true_corr_360     = nan(iterations, 1);
rand_corr_vec_360 = nan(iterations, 1);
 
% Pre-allocate results — 120 subset analysis
half1_av_hr_120   = nan(iterations, NUM_STIM_SUB);
half1_v_hr_120    = nan(iterations, NUM_STIM_SUB);
half1_a_hr_120    = nan(iterations, NUM_STIM_SUB);
half2_av_hr_120   = nan(iterations, NUM_STIM_SUB);
half2_v_hr_120    = nan(iterations, NUM_STIM_SUB);
half2_a_hr_120    = nan(iterations, NUM_STIM_SUB);
true_corr_120     = nan(iterations, 1);
rand_corr_vec_120 = nan(iterations, 1);
 
% Helper: compute per-stimulus HR (full 360) for a subset of participants.
% This uses the same procedure of measure split-half reliability as in 
% Results A. 
function hr_vec = compute_hr(ps_data, NUM_STIM, HIT, MISS)
    % Returns a 1 x NUM_STIM vector of hit rates
 
    hits   = zeros(1, NUM_STIM);
    trials = zeros(1, NUM_STIM);
 
    for i = 1:length(ps_data)
        % Block 1
        if ps_data(i).accept1 == 1
            actorid = ps_data(i).actorid1;
            for j = 1:18
                segmentid = ps_data(i).tesstim1(j);
                stimid    = 18 * (actorid - 1) + segmentid;
                ans       = ps_data(i).answertype1(j);
                if ans == HIT
                    hits(stimid)   = hits(stimid)   + 1;
                    trials(stimid) = trials(stimid) + 1;
                elseif ans == MISS
                    trials(stimid) = trials(stimid) + 1;
                end
            end
        end
        % Block 2
        if ps_data(i).accept2 == 1
            actorid = ps_data(i).actorid2;
            for j = 1:18
                segmentid = ps_data(i).tesstim2(j);
                stimid    = 18 * (actorid - 1) + segmentid;
                ans       = ps_data(i).answertype2(j);
                if ans == HIT
                    hits(stimid)   = hits(stimid)   + 1;
                    trials(stimid) = trials(stimid) + 1;
                elseif ans == MISS
                    trials(stimid) = trials(stimid) + 1;
                end
            end
        end
    end
 
    hr_vec = hits ./ trials;   % NaN where no trials (stimulus not seen by this half)
 
    % Clamp extremes to avoid Inf in norminv if needed elsewhere
    hr_vec(hr_vec == 1) = 0.9999;
    hr_vec(hr_vec == 0) = 0.0001;
end
 
% Helper: fit AV ~ A + V via OLS and return residuals (handles NaN rows).
% The residual for each stimulus is the portion of its AV_HR that is
% NOT explained by a linear combination of its A_HR and V_HR -- i.e.,
% the audiovisual-specific memorability left over after removing the
% additive contributions of the two unimodal conditions.
function resid = fit_av_resid(av_hr, a_hr, v_hr)
    % av_hr, a_hr, v_hr are N x 1 vectors
    % Rows with any NaN are excluded from the fit; their residuals are set to NaN
 
    valid = ~isnan(av_hr) & ~isnan(a_hr) & ~isnan(v_hr);
    resid = nan(size(av_hr));
 
    X = [ones(sum(valid), 1), a_hr(valid), v_hr(valid)];
    y = av_hr(valid);
    b = X \ y;                              % OLS: [intercept; beta_a; beta_v]
    resid(valid) = y - X * b;
end
 
% Main loop — computes full-360 HR once per half, then derives the 120-subset from it.
% On each of 1000 iterations: (1) independently split participants in
% each of the three conditions into two halves, (2) compute per-stimulus
% HR for each condition x half, (3) fit AV_HR ~ A_HR + V_HR separately
% within each half and take the residuals, then (4) correlate the two
% halves' residuals (rank-matched by stimulus) as the split-half
% reliability estimate, alongside a randomly-shuffled-pairing baseline
% for permutation-based significance testing (same logic as Results A).
for it = 1:iterations
 
    % if mod(it, 100) == 0
    %     disp(['Iteration ' num2str(it)]);
    % end
 
    % ---- Split each condition independently (between-subjects) ----
    idx_av = randperm(length(raw_av));
    h1_av  = idx_av(1 : floor(length(raw_av)/2));
    h2_av  = idx_av(floor(length(raw_av)/2)+1 : end);
 
    idx_v  = randperm(length(raw_v));
    h1_v   = idx_v(1 : floor(length(raw_v)/2));
    h2_v   = idx_v(floor(length(raw_v)/2)+1 : end);
 
    idx_a  = randperm(length(raw_a));
    h1_a   = idx_a(1 : floor(length(raw_a)/2));
    h2_a   = idx_a(floor(length(raw_a)/2)+1 : end);
 
    % ---- Compute full 360-stimulus HR for each condition x half ----
    hr1_av_360 = compute_hr(raw_av(h1_av), NUM_STIM, HIT, MISS);
    hr2_av_360 = compute_hr(raw_av(h2_av), NUM_STIM, HIT, MISS);
 
    hr1_v_360  = compute_hr(raw_v(h1_v),  NUM_STIM, HIT, MISS);
    hr2_v_360  = compute_hr(raw_v(h2_v),  NUM_STIM, HIT, MISS);
 
    hr1_a_360  = compute_hr(raw_a(h1_a),  NUM_STIM, HIT, MISS);
    hr2_a_360  = compute_hr(raw_a(h2_a),  NUM_STIM, HIT, MISS);
 
    % ---- Store 360 HRs ----
    half1_av_hr_360(it,:) = hr1_av_360;
    half1_v_hr_360(it,:)  = hr1_v_360;
    half1_a_hr_360(it,:)  = hr1_a_360;
    half2_av_hr_360(it,:) = hr2_av_360;
    half2_v_hr_360(it,:)  = hr2_v_360;
    half2_a_hr_360(it,:)  = hr2_a_360;
 
    % ---- Derive the 120-subset HRs by indexing into the 360 vectors ----
    hr1_av_120 = hr1_av_360(ind_ah)';
    hr2_av_120 = hr2_av_360(ind_ah)';
    hr1_v_120  = hr1_v_360(ind_ah)';
    hr2_v_120  = hr2_v_360(ind_ah)';
    hr1_a_120  = hr1_a_360(ind_ah)';
    hr2_a_120  = hr2_a_360(ind_ah)';
 
    half1_av_hr_120(it,:) = hr1_av_120;
    half1_v_hr_120(it,:)  = hr1_v_120;
    half1_a_hr_120(it,:)  = hr1_a_120;
    half2_av_hr_120(it,:) = hr2_av_120;
    half2_v_hr_120(it,:)  = hr2_v_120;
    half2_a_hr_120(it,:)  = hr2_a_120;
 
    % ================= 360-stimulus analysis =================
    resid1_360 = fit_av_resid(hr1_av_360', hr1_a_360', hr1_v_360');
    resid2_360 = fit_av_resid(hr2_av_360', hr2_a_360', hr2_v_360');
 
    [c_true_360, ~]   = corr(resid1_360, resid2_360, 'type', 'Spearman', 'rows', 'complete');
    true_corr_360(it) = c_true_360;
 
    valid2_360                  = find(~isnan(resid2_360));
    resid2_360_shuf             = resid2_360;
    resid2_360_shuf(valid2_360) = resid2_360(valid2_360(randperm(length(valid2_360))));
 
    [c_rand_360, ~]       = corr(resid1_360, resid2_360_shuf, 'type', 'Spearman', 'rows', 'complete');
    rand_corr_vec_360(it) = c_rand_360;
 
    % ================= 120-subset analysis =================
    resid1_120 = fit_av_resid(hr1_av_120, hr1_a_120, hr1_v_120);
    resid2_120 = fit_av_resid(hr2_av_120, hr2_a_120, hr2_v_120);
 
    [c_true_120, ~]   = corr(resid1_120, resid2_120, 'type', 'Spearman', 'rows', 'complete');
    true_corr_120(it) = c_true_120;
 
    valid2_120                  = find(~isnan(resid2_120));
    resid2_120_shuf             = resid2_120;
    resid2_120_shuf(valid2_120) = resid2_120(valid2_120(randperm(length(valid2_120))));
 
    [c_rand_120, ~]       = corr(resid1_120, resid2_120_shuf, 'type', 'Spearman', 'rows', 'complete');
    rand_corr_vec_120(it) = c_rand_120;
 
end
 
% Assemble summary tables (one row per iteration)
results_table_360 = table( ...
    true_corr_360, rand_corr_vec_360, ...
    'VariableNames', {'true_consistency_r', 'random_consistency_r'});
 
results_table_120 = table( ...
    true_corr_120, rand_corr_vec_120, ...
    'VariableNames', {'true_consistency_r', 'random_consistency_r'});
 
% Summary stats — 360
mean_true_360 = mean(true_corr_360, 'omitnan');
sbr_true_360  = 2*mean_true_360 / (1 + mean_true_360);   % Spearman-Brown correction
p_val_360     = (sum(abs(rand_corr_vec_360) >= abs(mean_true_360)) + 1) / (iterations + 1);
 
fprintf('\n--- AV Residual Consistency (all 360 stimuli) ---\n');
fprintf('Mean true Spearman r     = %.4f\n', mean_true_360);
fprintf('Spearman-Brown corrected = %.4f\n', sbr_true_360);
fprintf('Permutation p-value      = %.4f\n', p_val_360);
fprintf('Mean random r            = %.4f\n', mean(rand_corr_vec_360, 'omitnan'));
 
% Summary stats — 120 subset
mean_true_120 = mean(true_corr_120, 'omitnan');
sbr_true_120  = 2*mean_true_120 / (1 + mean_true_120);   % Spearman-Brown correction
p_val_120     = (sum(abs(rand_corr_vec_120) >= abs(mean_true_120)) + 1) / (iterations + 1);
 
fprintf('\n--- AV Residual Consistency (top-120 stimuli) ---\n');
fprintf('Mean true Spearman r     = %.4f\n', mean_true_120);
fprintf('Spearman-Brown corrected = %.4f\n', sbr_true_120);
fprintf('Permutation p-value      = %.4f\n', p_val_120);
fprintf('Mean random r            = %.4f\n', mean(rand_corr_vec_120, 'omitnan'));

save('consistency_results.mat','cons','true_corr_360','rand_corr_vec_360', ...
         'sbr_true_360','p_val_360','true_corr_120','rand_corr_vec_120', ...
         'sbr_true_120','p_val_120');

% III. Results B. (4) plot — Residual split-half consistency: intact vs. shuffled
% 360-stimulus set
fig1 = figure('Color',[0.17 0.19 0.23]);
ax = axes('Color',[0.17 0.19 0.23], 'XColor','w', 'YColor','w'); hold on;

histogram(rand_corr_vec_360, 30, 'Normalization','probability', ...
    'FaceColor',[0.6 0.6 0.6], 'EdgeColor','none', 'FaceAlpha',0.85, ...
    'DisplayName','Shuffled data');
histogram(true_corr_360, 30, 'Normalization','probability', ...
    'FaceColor',[0.34 0.66 0.85], 'EdgeColor','none', 'FaceAlpha',0.85, ...
    'DisplayName','Intact data');

xline(mean(rand_corr_vec_360,'omitnan'), '--', 'Color',[0.75 0.75 0.75], 'LineWidth',1.2, 'HandleVisibility','off');
xline(mean_true_360, '--', 'Color',[0.34 0.66 0.85], 'LineWidth',1.2, 'HandleVisibility','off');

xlabel('Correlational coefficient', 'Color','w');
ylabel('Probability', 'Color','w');
title('AV Residual Split-Half Consistency -- All 360 Stimuli', 'Color','w');
legend('Location','northeast', 'TextColor','w', 'Color',[0.17 0.19 0.23], 'EdgeColor','w');
text(0.05, 0.95, sprintf('mean r = %.3f, p = %.4f', mean_true_360, p_val_360), ...
    'Units','normalized','VerticalAlignment','top', 'Color','w');
set(ax, 'GridColor',[0.4 0.4 0.4]);
print(fig1, '-depsc', 'residualConsistency_360');
 
% Interpretation: A significant permutation p-value (p_val_360 and/or
% p_val_120 below .05) indicates that the AV_HR variance left over after
% accounting for A_HR and V_HR is not just noise -- it is a reliable,
% stimulus-specific audiovisual effect that individual unimodal HRs do
% not capture. Reliability holds for the full 360-stimulus set and is
% (qualitatively) stronger (higher Spearman-Brown r) in the top-120 
% high-A_HR subset, which suggests that when speech is highly memorable and
% its accompanying gestures also contribute to the overall audiovisual
% memorability, the interaction between the speech and gesture together
% create additional information that participants consistently latch on to
% for memory.

%% III. Results B. (5) Correlating the AV_HR residual with AV_HR, V_HR, and A_HR
% Computes the full-sample residual of AV_HR ~ A_HR + V_HR (using the
% same fit_av_resid() local function defined in the split-half residual
% reliability section above) and correlates it with each of the three
% raw HR vectors. Note: because resid_av is constructed to be
% *linearly* orthogonal to hr_a and hr_v (OLS residuals by definition
% have zero Pearson correlation with their own predictors), the
% Pearson correlations with hr_a/hr_v below should come out ~0 as a
% sanity check on the regression itself. The Spearman correlations are
% reported for consistency with the rest of the script's correlational
% analyses, and can be nonzero even when Pearson is ~0, since rank
% correlation is sensitive to nonlinear/monotonic structure that OLS
% residualization does not remove.

resid_av = fit_av_resid(hr_av, hr_a, hr_v);   % raw (non-logit) HR, matching III.B.4

% Spearman correlations
[rho_resid_av, p_resid_av] = corr(resid_av, hr_av, 'Type','Spearman','rows','complete');
[rho_resid_v,  p_resid_v ] = corr(resid_av, hr_v,  'Type','Spearman','rows','complete');
[rho_resid_a,  p_resid_a ] = corr(resid_av, hr_a,  'Type','Spearman','rows','complete');

% Pearson correlations (sanity check: resid_av vs a/v predictors should be ~0)
[r_resid_av, pp_resid_av] = corr(resid_av, hr_av, 'Type','Pearson','rows','complete');
[r_resid_v,  pp_resid_v ] = corr(resid_av, hr_v,  'Type','Pearson','rows','complete');
[r_resid_a,  pp_resid_a ] = corr(resid_av, hr_a,  'Type','Pearson','rows','complete');

fprintf('\n--- AV Residual vs. Raw HR Correlations ---\n');
fprintf('resid_av vs AV_HR: Spearman rho = %.4f (p = %.4f), Pearson r = %.4f (p = %.4f)\n', ...
    rho_resid_av, p_resid_av, r_resid_av, pp_resid_av);
fprintf('resid_av vs V_HR:  Spearman rho = %.4f (p = %.4f), Pearson r = %.4f (p = %.4f)\n', ...
    rho_resid_v, p_resid_v, r_resid_v, pp_resid_v);
fprintf('resid_av vs A_HR:  Spearman rho = %.4f (p = %.4f), Pearson r = %.4f (p = %.4f)\n', ...
    rho_resid_a, p_resid_a, r_resid_a, pp_resid_a);

% III. Results B. (5) plot — Scatterplots of AV_HR residual vs. V_HR and A_HR
% Residual vs. Visual-only HR
fig3 = figure;
valid_v = ~isnan(resid_av) & ~isnan(hr_v);
scatter(hr_v(valid_v), resid_av(valid_v), 'filled'); hold on;
p1 = polyfit(hr_v(valid_v), resid_av(valid_v), 1);
xfit = linspace(min(hr_v(valid_v)), max(hr_v(valid_v)), 100);
plot(xfit, polyval(p1, xfit), 'r-', 'LineWidth', 1.5);
xlabel('Visual-Only HR'); ylabel('AV_{HR} Residual');
title('Residual vs. V_{HR}');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_resid_v, p_resid_v), ...
    'Units','normalized','VerticalAlignment','top');
print(fig3, '-depsc', 'residualVsVisualHR');

% Residual vs. Audio-only HR
fig4 = figure;
valid_a = ~isnan(resid_av) & ~isnan(hr_a);
scatter(hr_a(valid_a), resid_av(valid_a), 'filled'); hold on;
p2 = polyfit(hr_a(valid_a), resid_av(valid_a), 1);
xfit = linspace(min(hr_a(valid_a)), max(hr_a(valid_a)), 100);
plot(xfit, polyval(p2, xfit), 'r-', 'LineWidth', 1.5);
xlabel('Audio-Only HR'); ylabel('AV_{HR} Residual');
title('Residual vs. A_{HR}');
text(0.05, 0.95, sprintf('\\rho = %.3f, p = %.3g', rho_resid_a, p_resid_a), ...
    'Units','normalized','VerticalAlignment','top');
print(fig4, '-depsc', 'residualVsAudioHR');

%% III. Results B. (6) (Figure 3) Consistency of memorability (HR) across participants split randomly into halves
RESID_SET = 360;   % 360 = residuals across all stimuli; 120 = top-120 high-A_HR subset
outFile   = 'Figure3_splithalf_consistency.svg';
 
colIntact = [0.34 0.66 0.85];   % same blue as the residual plot in the main script
colNull   = [0.60 0.60 0.60];   % same gray as the null distribution in the main script
nBins     = 30;
 
% Check that required variables exist
need = {'cons','true_corr_360','rand_corr_vec_360','sbr_true_360','p_val_360'};
if RESID_SET == 120
    need = [need, {'true_corr_120','rand_corr_vec_120','sbr_true_120','p_val_120'}];
end
for i = 1:numel(need)
    if ~exist(need{i},'var')
        error('Missing variable "%s". See STEP 1 at the top of this file.', need{i});
    end
end
 
% Assemble the four panels (order = A, B, C, D -> top row, then bottom row)
if RESID_SET == 120
    res = struct('intact',true_corr_120,'shuffled',rand_corr_vec_120, ...
                 'sbr',sbr_true_120,'p',p_val_120);
else
    res = struct('intact',true_corr_360,'shuffled',rand_corr_vec_360, ...
                 'sbr',sbr_true_360,'p',p_val_360);
end
 
panel(1) = struct('name','(A) Visual-only',          'intact',cons.v.intact,  'shuffled',cons.v.shuffled,  'sbr',cons.v.sbr,  'p',cons.v.p);
panel(2) = struct('name','(B) Audio-only',           'intact',cons.a.intact,  'shuffled',cons.a.shuffled,  'sbr',cons.a.sbr,  'p',cons.a.p);
panel(3) = struct('name','(C) Audiovisual',          'intact',cons.av.intact, 'shuffled',cons.av.shuffled, 'sbr',cons.av.sbr, 'p',cons.av.p);
panel(4) = struct('name','(D) Audiovisual residual', 'intact',res.intact,     'shuffled',res.shuffled,     'sbr',res.sbr,     'p',res.p);
 
% Plot
fig = figure('Color','w','Units','inches','Position',[1 1 7 5.5]);
tl  = tiledlayout(fig, 2, 2, 'TileSpacing','compact', 'Padding','compact');
 
for k = 1:4
    ax = nexttile(tl); hold(ax,'on');
 
    xi = panel(k).intact(:);
    xn = panel(k).shuffled(:);
 
    % shared bin edges so the two histograms are directly comparable
    lo = min([xi; xn]); hi = max([xi; xn]);
    edges = linspace(lo, hi, nBins+1);
 
    histogram(ax, xn, edges, 'Normalization','probability', ...
        'FaceColor',colNull, 'EdgeColor','none', 'FaceAlpha',0.85, ...
        'DisplayName','Shuffled data (null)');
    histogram(ax, xi, edges, 'Normalization','probability', ...
        'FaceColor',colIntact, 'EdgeColor','none', 'FaceAlpha',0.85, ...
        'DisplayName','Intact data');
 
    % dashed lines at the means (the intact mean = split-half consistency)
    xline(ax, mean(xn,'omitnan'), '--', 'Color',[0.35 0.35 0.35], 'LineWidth',1.2, 'HandleVisibility','off');
    xline(ax, mean(xi,'omitnan'), '--', 'Color',[0.10 0.40 0.65], 'LineWidth',1.2, 'HandleVisibility','off');
 
    % title + stats subtitle
    if panel(k).p < .001
        pstr = 'p < .001';
    else
        pstr = sprintf('p = %.3f', panel(k).p);
    end
    title(ax, panel(k).name, 'FontWeight','bold', 'FontSize',10);
    subtitle(ax, sprintf('mean r = %.2f, r_{SB} = %.2f, %s', mean(xi,'omitnan'), panel(k).sbr, pstr), ...
        'FontSize',9);
    ax.TitleHorizontalAlignment = 'left';
 
    set(ax, 'FontName','Arial', 'FontSize',9, 'Box','off', 'TickDir','out', 'LineWidth',0.75);
 
    xlim(ax, [-0.2 0.6]);
    xticks(ax, -0.2:0.2:0.6);

    if k == 1
        axLegend = ax;
    end
end
 
xlabel(tl, 'Split-half correlation (Spearman \rho)', 'FontName','Arial', 'FontSize',10);
ylabel(tl, 'Probability',                            'FontName','Arial', 'FontSize',10);
 
% one shared legend under the grid
lg = legend(axLegend, 'Orientation','horizontal', 'Box','off', 'FontName','Arial', 'FontSize',9);
lg.Layout.Tile = 'south';
 
% Save as SVG (vector)
set(fig, 'Renderer','painters');
print(fig, outFile, '-dsvg');
fprintf('Saved %s\n', outFile);

 



%% MANUAL CODED SEMANTIC FEATURES
%% III. Results C. (1) Correlations between number of gesture strategies vs. AV_HR or V_HR
% Tests whether stimuli that use more distinct gesture "strategies" (explaining 
% the Piagetian's liquid conservation problem) tend to be more or less memorable,
% separately for the audiovisual and visual-only conditions.

% Correlation: number of gesture strategies vs. AV_HR (memorability)
[rho_av, p_av] = corr(hr_av, Tstimdata_cd.num_gesture_strategy, 'Type', 'Spearman');
 
fprintf('\n--- Gesture Strategy Count vs. AV_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_av, p_av);
if p_av < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: number of gesture strategies vs. V_HR (memorability)
[rho_v, p_v] = corr(hr_v, Tstimdata_cd.num_gesture_strategy, 'Type', 'Spearman');
 
fprintf('\n--- Gesture Strategy Count vs. V_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v, p_v);
if p_v < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end

% Interpretation: The number of gesture strategies positively predicted
% visual-only HR (rho = .17, p < .001) -- more informative gestures
% (those using more strategies) were better remembered when presented
% alone. It did not predict audiovisual HR (p > .05), consistent with
% audiovisual memorability being driven mainly by speech rather than by
% gesture's own semantic content.

%% III. Results C. (1.1) Correlations between Number of Gestures vs. AV_HR or V_HR
% Section III.C.(1) tested whether the number of explanatory strategies in 
% gesture predicts memorability. This effect could be confounded with the 
% sheer number of gestures a speaker produced,
% regardless of whether each gesture conveys a strategy, as producing more 
% gestures could be associated with a greater likelihood of producing 
% meaningful gestures (gestures that contain explanatory strategies) This section
% repeats the same correlational test using three broader gesture counts
% to help rule that possibility in or out:
%
% * |NumOfGesture_Strategy| -- number of gestures that convey a
% explanatory strategy (note that there could be multiple gestures
% illustrating the same explanatory strategy)
% * |NumOfGesture_Other| -- number of gestures that do not convey a
% strategy 
% * |NumOfGesture_Total| -- total number of gestures produced,
% strategic and non-strategic combined
 
% Correlation: number of strategic gestures vs. AV_HR (memorability)
[rho_av_strategy, p_av_strategy] = corr(hr_av, Tstimdata_cd.NumOfGesture_Strategy, 'Type', 'Spearman');
 
fprintf('\n--- Number of Strategic Gestures vs. AV_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_av_strategy, p_av_strategy);
if p_av_strategy < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: number of non-strategic (other) gestures vs. AV_HR (memorability)
[rho_av_other, p_av_other] = corr(hr_av, Tstimdata_cd.NumOfGesture_Other, 'Type', 'Spearman');
 
fprintf('\n--- Number of Non-Strategic (Other) Gestures vs. AV_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_av_other, p_av_other);
if p_av_other < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: total number of gestures vs. AV_HR (memorability)
[rho_av_total, p_av_total] = corr(hr_av, Tstimdata_cd.NumOfGesture_Total, 'Type', 'Spearman');
 
fprintf('\n--- Total Number of Gestures vs. AV_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_av_total, p_av_total);
if p_av_total < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: number of strategic gestures vs. V_HR (memorability)
[rho_v_strategy, p_v_strategy] = corr(hr_v, Tstimdata_cd.NumOfGesture_Strategy, 'Type', 'Spearman');
 
fprintf('\n--- Number of Strategic Gestures vs. V_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v_strategy, p_v_strategy);
if p_v_strategy < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: number of non-strategic (other) gestures vs. V_HR (memorability)
[rho_v_other, p_v_other] = corr(hr_v, Tstimdata_cd.NumOfGesture_Other, 'Type', 'Spearman');
 
fprintf('\n--- Number of Non-Strategic (Other) Gestures vs. V_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v_other, p_v_other);
if p_v_other < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: total number of gestures vs. V_HR (memorability)
[rho_v_total, p_v_total] = corr(hr_v, Tstimdata_cd.NumOfGesture_Total, 'Type', 'Spearman');
 
fprintf('\n--- Total Number of Gestures vs. V_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v_total, p_v_total);
if p_v_total < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Interpretation: If the number of unique strategies in gesture predict
% memorability (as in III.C.(1)) while the number of gesture doesn't, that
% supports the claim that the meaning of gesture, rather than its sheer 
% quantity, predicts gesture memorability. we found that neither the total 
% number of gestures, the number of strategy-illustrating gestures, nor the 
% number of other gestures predicted visual-only HR (ps>.05). These results 
% suggest that more memorable gestures are not simply those containing more 
% individual gestures, but those conveying more informative content. For 
% audiovisual HR, the same pattern emerged except that the total number of 
% gestures (Spearman's ρ=.12, p=.02), suggesting that participants attended 
% more to gestures across the stimulus when they were embedded in speech. 
% Critically, the number of strategy-illustrating gestures did not predict 
% memorability in either condition, indicating that gesture memorability is 
% associated with gesture informativeness rather than gesture quantity.

%% III. Results C. (2) Correlations between number of speech strategies vs. AV_HR or V_HR
% Same as above, but for the number of distinct strategies used in
% speech (rather than gesture) to convey quantity information.

% Correlation: number of speech strategies vs. AV_HR (memorability)
[rho_av, p_av] = corr(hr_av, Tstimdata_cd.num_speech_strategy, 'Type', 'Spearman');
 
fprintf('\n--- Speech Strategy Count vs. AV_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_av, p_av);
if p_av < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end
 
% Correlation: number of speech strategies vs. V_HR (memorability)
[rho_v, p_v] = corr(hr_v, Tstimdata_cd.num_speech_strategy, 'Type', 'Spearman');
 
fprintf('\n--- Speech Strategy Count vs. V_HR (Spearman correlation) ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v, p_v);
if p_v < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end

% Interpretation: The number of speech strategies positively predicted
% both audiovisual HR (rho = .18, p < .001) and, surprisingly,
% visual-only HR (rho = .19, p < .001) -- surprising because
% visual-only participamts never heard the speech. This suggests informative
% speech co-occurs with informative gesture, i.e., strategy information
% is shared across modalities rather than confined to one.

%% III. Results C. (3) Correlations between number of gesture vs. speech strategy types
% The 10 possible strategies were grouped into 5 broader types
% (dimension, identity, count/equate, add/subtract, actions; see Table 1 in manuscript). 
% This tests whether speakers who produce more informative speech also produce 
% more informative gesture (i.e., whether gesture and speech
% richness co-vary within a stimulus).

% Correlation: number of gesture strategies vs. number of speech strategies
[rho_v, p_v] = corr(Tstimdata_cd.num_gesture_strategy_type, Tstimdata_cd.num_speech_strategy_type, 'Type', 'Spearman');
 
fprintf('\n--- Gesture Strategy Type vs. Speech Strategy Type ---\n');
fprintf('  rho = %.3f, p = %.4f\n', rho_v, p_v);
if p_v < 0.05
    fprintf('  --> Significant correlation (p < 0.05)\n');
else
    fprintf('  --> Not significant (p >= 0.05)\n');
end

% Interpretation: The number of strategy types conveyed in gesture and in
% speech were positively correlated (rho = .23, p < .001), confirming
% that gesture and speech richness co-vary within a stimulus rather than
% trading off against each other.

%% III. Results C. (4) Linear regression: V_HR predicted by information unique to speech and gesture and shared between modalities
% Decomposes each stimulus's strategy information into three
% non-overlapping counts -- strategies conveyed only in speech, only in
% gesture, or redundantly in both -- and tests which of these predicts
% visual-only memorability (V_HR).
num_speech_strategy_uniqueToSpeech = array2table(Tstimdata_cd.num_speech_strategy_uniqueToSpeech);
num_speech_strategy_uniqueToSpeech.Properties.VariableNames = {'num_speech_strategy_uniqueToSpeech'};

num_gesture_strategy_uniqueToGesture = array2table(Tstimdata_cd.num_gesture_strategy_uniqueToGesture);
num_gesture_strategy_uniqueToGesture.Properties.VariableNames = {'num_gesture_strategy_uniqueToGesture'};

num_strategy_sharedBetweenModalities = array2table(Tstimdata_cd.num_strategy_sharedBetweenModalities);
num_strategy_sharedBetweenModalities.Properties.VariableNames = {'num_strategy_sharedBetweenModalities'};

tbl = [hr_av_logit, hr_v_logit, hr_a_logit, ...
    num_speech_strategy_uniqueToSpeech, ...
    num_gesture_strategy_uniqueToGesture, ...
    num_strategy_sharedBetweenModalities];

lme = fitglme(tbl, 'hr_v_logit ~ num_speech_strategy_uniqueToSpeech + num_gesture_strategy_uniqueToGesture + num_strategy_sharedBetweenModalities');
disp(lme);
sprintf('Adjusted R^2 = %.4f', lme.Rsquared.Adjusted)

% Overall model significance via F-test
% Coefficient order: [Intercept, speech, gesture, shared]
numCoeffs = length(lme.Coefficients.Estimate);
H = [zeros(numCoeffs-1, 1), eye(numCoeffs-1)];  % test all predictors jointly, excluding intercept

[pVal, F, DF1, DF2] = coefTest(lme, H);

fprintf('Overall model F-test: F(%d,%.1f) = %.4f, p = %.4g\n', DF1, DF2, F, pVal);

% Interpretation: The model was significant overall (adjusted R^2 = .04,
% p < .001, AIC = 571). Gesture-unique (beta = .10, p = .03),
% speech-unique (beta = .09, p = .01), and shared (beta = .18, p < .001)
% information all significantly predicted visual-only memory -- even
% though participants in this condition never heard speech. This again
% points to modality linkage through shared meaning, rather than gesture
% memorability depending only on information visible in gesture itself.







%% MEDIAPIPE GESTURE VISUAL FORM FEATURES
% Assembles the full set of MediaPipe-derived kinematic features
% describing the visual form of each stimulus's gestures:
%
% * *Landmarks (LM)* -- raw hand/body keypoint positions
% * *Scale (SC)* -- overall size of the gesture space used
% * *Track length (TL)* -- total distance traveled by the hands
% * *Distance between hands (DS)*
% * *Magnitude (MG)* -- displacement size
% * *Direction (DR)* -- movement direction (0-360 degrees)
% * *Speed (SP)*
% * *Acceleration (ACC)*
%
% Each feature was computed per-second and/or over the whole stimulus
% (overall); this section builds one wide table of these features per
% stimulus, drops redundant/uninformative columns (visibility scores,
% overall-only duplicates, and non-direction plane components), and
% z-scores every remaining column so that regression coefficients below
% are on a comparable scale.

% xyz data for second, overall (save plane data for direction)
mp = [Tstimdata_mp.m_array, Tstimdata_mp.sd_array, ...
    Tstimdata_mp.scale_overall, Tstimdata_mp.scale_second_m, Tstimdata_mp.scale_second_sd, ...
    Tstimdata_mp.track_length_second_m, Tstimdata_mp.track_length_second_sd, Tstimdata_mp.track_length_total, ...
    Tstimdata_mp.hand_distance_second_m, Tstimdata_mp.hand_distance_second_sd, ...
    Tstimdata_mp.magnitude_second_m, Tstimdata_mp.magnitude_second_sd, Tstimdata_mp.magnitude_net, ...
    Tstimdata_mp.direction_second_m, Tstimdata_mp.direction_second_sd, Tstimdata_mp.direction_net, ...
    Tstimdata_mp.speed_second_m, Tstimdata_mp.speed_second_sd, Tstimdata_mp.speed_overall, ...
    Tstimdata_mp.acceleration_second_m, Tstimdata_mp.acceleration_second_sd, ...
    Tstimdata_mp.corr_bw_hands,...
    Tstimdata_mp.direction_second_diagnal_m, Tstimdata_mp.direction_second_diagnal_sd, Tstimdata_mp.direction_net_diagnal];

% Drop visibility columns, overall-level duplicates of per-second
% features, and non-direction plane components -- keeping only the
% 0-360 degree direction values among the plane-level features.
mp(:,[4,8,12,16,47,51,55:58,62,66,70:73,77,81,85:88,92,96,106:111,121:126,136:141,154,158,162:165,169,173,177:180,184,188,192:195,199,203,207:210,214,218,222:240]) = [];
headers = mp.Properties.VariableNames;

% zscore each parameter
mp_zscore = zscore(table2array(mp),0,1);
mp_zscore = array2table(mp_zscore);
mp_zscore.Properties.VariableNames = headers;

%% IV. Results D. (1) Linear regressions: V_HR and AV_HR predicted by distance- or speed-related features in separate models
% The z-scored MediaPipe features are split into two conceptual groups --
% "scale" features (distance-related features and direction: direction, distance between
% hands, track length, magnitude, etc.) and "speed" features (speed,
% acceleration) -- to see how gesture scale and speed explain memorability 
% (in separate models), |stepwiselm| performs forward/backward stepwise
% selection within each group of parameters to arrive at a parsimonious linear model.
tbl = [hr_av_logit hr_v_logit hr_a_logit mp_zscore];
tbl_scale = [hr_av_logit hr_v_logit hr_a_logit mp_zscore(:,1:108)]; % scale (direction, distance bw hands, etc. take out visibility) col 4-111
tbl_speed = [hr_av_logit hr_v_logit hr_a_logit mp_zscore(:,109:153)]; % speed (speed, acceleration)  col 112-156

% stepwise lm
tbl = [mp_zscore(:,1:108) hr_av_logit]; % scale parameters predicting AV_HR
lme_av_scale = stepwiselm(tbl);disp(lme_av_scale); sprintf('AIC = %.4f', lme_av_scale.ModelCriterion.AIC)

tbl = [mp_zscore(:,109:153) hr_av_logit]; % speed parameters predicting AV_HR
lme_av_speed = stepwiselm(tbl);disp(lme_av_speed); sprintf('AIC = %.4f', lme_av_speed.ModelCriterion.AIC)

tbl = [mp_zscore(:,1:108) hr_v_logit]; % scale parameters predicting V_HR
lme_v_scale = stepwiselm(tbl);disp(lme_v_scale); sprintf('AIC = %.4f', lme_v_scale.ModelCriterion.AIC)

tbl = [mp_zscore(:,109:153) hr_v_logit]; % speed parameters predicting V_HR
lme_v_speed = stepwiselm(tbl);disp(lme_v_speed); sprintf('AIC = %.4f', lme_v_speed.ModelCriterion.AIC)

% Interpretation: Distance-related parameters significantly
% predicted both visual-only HR (adjusted R^2 = .02, p = .01,
% AIC = 574) and audiovisual HR (adjusted R^2 = .05, p < .001,
% AIC = 687); speed-related parameters did not predict either (both
% p > .05). Gesture length and distance -- which are directly relevant
% to reasoning about liquid conservation -- predict memorability better
% than gesture speed or manner, which are not directly tied to the
% conservation problem being explained.

%% Including all parameters (using Lasso) to avoid selecting a subset of predictors using stepwiselm
% Reason to use Lasso rather than lme: lasso handles multicollinearity in
% a principled way by shrinking redundant predictors' coefficients toward
% zero, rather than pretending the redundancy isn't there; OLS-based lme
% functions cannot proceed reliably with high multicollinearity between
% predictors. The local function below fits a cross-validated lasso,
% keeps only the predictors that survive shrinkage at the 1-SE lambda,
% and refits those in |fitglme| to get interpretable inferential
% statistics (coefficients, SEs, p-values, adjusted R^2).

% ---- Run all four models ----
run_lasso_glme(mp_zscore, hr_av_logit, 1:108,   'hr_av_logit');
run_lasso_glme(mp_zscore, hr_av_logit, 109:153, 'hr_av_logit');
run_lasso_glme(mp_zscore, hr_v_logit,  1:108,   'hr_v_logit');
run_lasso_glme(mp_zscore, hr_v_logit,  109:153, 'hr_v_logit');

% Interpretation: There may be concerns that the stepwise regression used in
% the last subsection picks a subset of predictors that account for limited
% variance in memorability. Here, Lasso regression, which includes
% all predictors (addressing multicollinearity by reducing weights of collinear
% predictors), results in unsuccessful fit or worse model fit (greater AIC).
% This suggests that using the stepwiselm function provided by MATLAB to
% determine predictors that maximize model fit is sufficient.

% ---- Local function ----
function lme_selected = run_lasso_glme(mp_zscore, outcomeTbl, colRange, outcomeName)
    % Fits a cross-validated lasso of outcomeTbl on the z-scored MediaPipe
    % columns in colRange, keeps predictors surviving the 1-SE lambda,
    % and refits them with fitglme for inferential statistics.
    X = table2array(mp_zscore(:,colRange));
    y = table2array(outcomeTbl);
    predictorNames = mp_zscore.Properties.VariableNames(colRange);

    fprintf('\n========== %s ~ columns %d:%d ==========\n', outcomeName, colRange(1), colRange(end));

    % Fit lasso with cross-validation
    [B, FitInfo] = lasso(X, y, 'CV', 10, 'PredictorNames', predictorNames);

    % Use the 1SE lambda (parsimonious, more stable given collinearity)
    idx = FitInfo.Index1SE;
    coef = B(:, idx);
    selectedVars = predictorNames(coef ~= 0);

    fprintf('Lambda (1SE) = %.4f | Predictors selected: %d of %d\n', ...
        FitInfo.Lambda(idx), sum(coef ~= 0), numel(predictorNames));

    if isempty(selectedVars)
        fprintf('No predictors survived lasso shrinkage -- skipping refit.\n');
        lme_selected = [];
        return
    end

    % Refit selected variables in fitglme for inferential stats
    tbl_selected = [mp_zscore(:, selectedVars), outcomeTbl];
    formula = [outcomeName ' ~ ' strjoin(selectedVars, ' + ')];
    lme_selected = fitglme(tbl_selected, formula);

    disp(lme_selected);
    fprintf('Adjusted R^2 = %.4f\n', lme_selected.Rsquared.Adjusted);
end

%% IV. Results D. (2) Linear regressions: V_HR and AV_HR predicted by semantic features and distance/speed related features in separate models
% Combines the manually coded semantic feature (number of gesture
% strategies, z-scored) with the full set of MediaPipe kinematic
% features in one stepwise model, separately predicting visual-only and
% audiovisual memorability, to see whether visual-form and semantic
% gesture features each contribute independent predictive value.
num_gesture_strategy_zscore = array2table(zscore(Tstimdata_cd.num_gesture_strategy));
num_gesture_strategy_zscore.Properties.VariableNames = {'num_gesture_strategy_zscore'};

% stepwise lm
tbl = [hr_v_logit, num_gesture_strategy_zscore, mp_zscore];
lme = stepwiselm(tbl, 'ResponseVar', 'hr_v_logit');disp(lme);sprintf('AIC = %.4f', lme.ModelCriterion.AIC)

tbl = [hr_av_logit, num_gesture_strategy_zscore, mp_zscore];
lme = stepwiselm(tbl, 'ResponseVar', 'hr_av_logit');disp(lme);sprintf('AIC = %.4f', lme.ModelCriterion.AIC)

% Interpretation: For visual-only HR, the combined model was significant
% (adjusted R^2 = .04, p < .001, AIC = 568), with both the number of
% gesture strategies (beta = .09, p < .001) and a distance-related form
% feature (SD of vertical hand distance; beta = -.07, p = .02) as
% significant predictors. For audiovisual HR, several distance-related
% features (scale, magnitude, and hand distance on the vertical and
% sagittal dimensions) and a direction feature were significant
% predictors (adjusted R^2 = .06, p < .001, AIC = 687), but the number
% of gesture strategies was not -- consistent with participants relying
% on speech rather than gesture semantics when speech is present.
% Gesture's distance-related visual form continues to predict
% memorability regardless of modality.

%% Count dimension vs. non-dimension strategies for Gesture and Speech
% Assumes the coding table is already loaded, e.g.:
% data_cd = load('data_coding.mat');   % struct
% Tstimdata_cd = data_cd.data_cd;      % the actual table

dimStrategies    = {'CP','CP-MIS','CMP-HEIGHT','CMP-WIDTH','CMP-VG'};
nonDimStrategies = {'ID','CE','AS','TR','RV'};

gestureCols = {'GestureStrategy1','GestureStrategy2','GestureStrategy3', ...
               'GestureStrategy4','GestureStrategy5'};
speechCols  = {'SpeechStrategy1','SpeechStrategy2','SpeechStrategy3', ...
               'SpeechStrategy4','SpeechStrategy5','SpeechStrategy6'};

T_gesture = countStrategyTypes(Tstimdata_cd, gestureCols, dimStrategies, nonDimStrategies);
T_speech  = countStrategyTypes(Tstimdata_cd, speechCols,  dimStrategies, nonDimStrategies);

% Summary stats: mean, range, total for each column
gestureSummary = summarizeCounts(T_gesture);
speechSummary  = summarizeCounts(T_speech);

disp('--- T_gesture summary (Dimension vs Non-Dimension) ---');
disp(gestureSummary);
disp('--- T_speech summary (Dimension vs Non-Dimension) ---');
disp(speechSummary);

% Paired t-tests: Dimension vs Non-Dimension counts (same rows/participants)
[h_g, p_g, ci_g, stats_g] = ttest(T_gesture.Dimension, T_gesture.NonDimension);
[h_s, p_s, ci_s, stats_s] = ttest(T_speech.Dimension,  T_speech.NonDimension);

fprintf('\nGesture: t(%d) = %.3f, p = %.4f, h = %d\n', stats_g.df, stats_g.tstat, p_g, h_g);
fprintf('Speech:  t(%d) = %.3f, p = %.4f, h = %d\n', stats_s.df, stats_s.tstat, p_s, h_s);

% ---- Local functions ----
function T_counts = countStrategyTypes(T, cols, dimSet, nonDimSet)
    % Counts, per row, how many of the listed columns fall into the
    % "dimension" set vs the "non-dimension" set of strategy labels.
    nRows = height(T);
    dimCount    = zeros(nRows,1);
    nonDimCount = zeros(nRows,1);

    for i = 1:nRows
        for c = 1:numel(cols)
            val = T.(cols{c})(i);

            % Normalize value to a plain char, tracking missingness
            % per the original type (char/string/categorical/numeric
            % all define "missing" differently).
            if iscell(val)
                val = val{1};
            end

            isMissingVal = false;
            if isstring(val)
                isMissingVal = ismissing(val);
                if ~isMissingVal
                    val = char(val);
                end
            elseif iscategorical(val)
                isMissingVal = isundefined(val);
                if ~isMissingVal
                    val = char(val);
                end
            elseif isnumeric(val)
                isMissingVal = isnan(val);
                val = '';
            elseif ischar(val)
                isMissingVal = isempty(val);
            end

            if isMissingVal
                continue
            end

            if ismember(val, dimSet)
                dimCount(i) = dimCount(i) + 1;
            elseif ismember(val, nonDimSet)
                nonDimCount(i) = nonDimCount(i) + 1;
            end
        end
    end

    T_counts = table(dimCount, nonDimCount, ...
        'VariableNames', {'Dimension','NonDimension'});
end

function S = summarizeCounts(T)
    % Mean, range, and total (sum) for each column of a 2-column count table.
    vars = T.Properties.VariableNames;
    data = T{:,:};
    Mean  = mean(data)';
    Range = (max(data) - min(data))';
    Total = sum(data)';
    S = table(Mean, Range, Total, 'RowNames', vars);
end

% Interpretation: Across the 360 stimuli, the number of strategies 
% illustrating container dimensions (height or width) is smaller than 
% non-dimensional strategies both in gesture and in speech. This suggests
% that the the predictability of distance-related form feature (vs.
% speed-related features) on gesture memorability is not due to the 
% dominance of distance-related strategies in speech and gesture 
% illustrating container dimensions. 






%% ONLINE CROWDSOURCED RATED FEATURES
%% V. Results E. (1) Linear regressions: V_HR and AV_HR predicted by rated features in separate models
% Tests whether crowdsourced subjective ratings of each stimulus
% (beauty, size, difficulty, typicality, familiarity, understandability)
% predict visual-only and audiovisual memorability. Ratings are first
% z-scored, then a correlation matrix is inspected for multicollinearity
% among the rated attributes before fitting each regression model. Upon
% addressing multicollinearity between attributes, there are 6 attributes
% left when participants rated on visual-only stimuli and 7 on audiovisual
% stimuli.

% process rating data (zscore each attribute)
Tstimdata_rt_zscore = array2table(zscore(table2array(Tstimdata_rt),0,1));
Tstimdata_rt_zscore.Properties.VariableNames = Tstimdata_rt.Properties.VariableNames;

% check multicollinearity bw 12 attributes 
[R,PValue] = corrplot(Tstimdata_rt_zscore);

% regression: HR ~ Beauty + Scale + Difficulty + Typicality + Familiarity + Understandable 
tbl = [Tstimdata_rt_zscore hr_v_logit hr_av_logit];

% V_HR
lme = fitglme(tbl,['hr_v_logit ~ beautiful + big + difficult + typical + familiar + understandable']); disp(lme);
[pVal,F,DF1,DF2] = coefTest(lme)
fprintf('Adjusted R^2 = %.4f\n', lme.Rsquared.Adjusted);
fprintf('pVal = %.4f\n', pVal);

% AV_HR
lme = fitglme(tbl,['hr_av_logit ~ beautiful + big + difficult + typical + familiar + understandable']); disp(lme);
[pVal,F,DF1,DF2] = coefTest(lme)
fprintf('Adjusted R^2 = %.4f\n', lme.Rsquared.Adjusted);
fprintf('pVal = %.4f\n', pVal);

% Interpretation: The model predicting visual-only HR was only marginally
% significant (p = .06) -- these human-rated gesture features, including
% scale of movement (which reliably predicts memorability in dance), do
% not predict memorability when gesture is presented without speech. The
% model predicting audiovisual HR was significant (adjusted R^2 = .03,
% p = .01, AIC = 699). In both models, gesture typicality was the only 
% significant predictor (visual-only: β=.08, p=.02; audiovisual: β=.11, p=.008)
% -- more typical gestures were more memorable, regardless whether speech 
% was present. The same pattern held when a separate group of raters 
% used audiovisual stimuli, suggesting this result is not simply due to 
% the absence of speech in the rated stimuli.

% if using data_rating_av.mat, comment this out:
% % V_HR
% lme = fitglme(tbl,['hr_v_logit ~ memorable + beautiful + big + difficult + typical + familiar + understandable']); disp(lme);
% [pVal,F,DF1,DF2] = coefTest(lme)
% fprintf('Adjusted R^2 = %.4f\n', lme.Rsquared.Adjusted);
% fprintf('pVal = %.4f\n', pVal);
% 
% % AV_HR
% lme = fitglme(tbl,['hr_av_logit ~ memorable + beautiful + big + difficult + typical + familiar + understandable']); disp(lme);
% [pVal,F,DF1,DF2] = coefTest(lme)
% fprintf('Adjusted R^2 = %.4f\n', lme.Rsquared.Adjusted);
% fprintf('pVal = %.4f\n', pVal);