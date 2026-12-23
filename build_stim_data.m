function stim_data = build_stim_data(ps_data, nActors, nSegments)
%BUILD_STIM_DATA Rebuild the stimulus-level struct from participant data.
%
%   stim_data = BUILD_STIM_DATA(ps_data) recomputes per-stimulus hit,
%   miss, false-alarm and correct-rejection counts (and the corresponding
%   rates hr / mr / far / crr) from a participant struct array, using the
%   same indexing and counting logic as data_cleaning.m. Run it after
%   excluding participants so that stimulus-level HR/FAR reflect only the
%   retained sample.
%
%   stim_data = BUILD_STIM_DATA(ps_data, nActors, nSegments) overrides the
%   defaults (20 actors x 18 segments = 360 stimuli).
%
%   Response-time fields are collected as well, for parity with the
%   original stim_data; note avg_rt* here is a plain mean over the
%   collected trial response times.

if nargin < 2 || isempty(nActors),   nActors   = 20; end
if nargin < 3 || isempty(nSegments), nSegments = 18; end

HIT  = 1;
MISS = 2;
FA   = 3;
CR   = 4;

nStim = nActors * nSegments;

fields = {'stimid', 'actorid', 'segmentid', 'psid', ...
    'anstype', 'hits', 'misses', 'falsealarms', 'correctrejections', ...
    'hr', 'mr', 'far', 'crr', ...
    'responsetime', 'rt_hits', 'rt_misses', 'rt_fa', 'rt_cr', ...
    'avg_rt', 'avg_rt_hits', 'avg_rt_misses', 'avg_rt_fa', 'avg_rt_cr'};
c = cell(length(fields),1);
stim_data = cell2struct(c, fields);

for i = 1:nStim
    stim_data(i).stimid = i;
end

for i = 1:length(ps_data)

    % participant id, whether stored as numeric or char/string
    if isnumeric(ps_data(i).id)
        ps_id_val = ps_data(i).id;
    else
        ps_id_val = str2double(ps_data(i).id);
    end

    for b = 1:2
        acceptField = sprintf('accept%d', b);
        actorField  = sprintf('actorid%d', b);
        testField   = sprintf('tesstim%d', b);
        ansField    = sprintf('answertype%d', b);
        rtField     = sprintf('tesresponsetime%d', b);

        if ps_data(i).(acceptField) ~= 1
            continue
        end

        actorid = ps_data(i).(actorField);
        ans_b   = ps_data(i).(ansField);

        hasRT = isfield(ps_data, rtField) && ~isempty(ps_data(i).(rtField));
        if hasRT
            rt_b = ps_data(i).(rtField);
        end

        for j = 1:nSegments
            segmentid = ps_data(i).(testField)(j);
            stimid    = nSegments * (actorid - 1) + segmentid;

            stim_data(stimid).actorid   = [stim_data(stimid).actorid, actorid];
            stim_data(stimid).segmentid = [stim_data(stimid).segmentid, segmentid];
            stim_data(stimid).psid      = [stim_data(stimid).psid, ps_id_val];
            stim_data(stimid).anstype   = [stim_data(stimid).anstype, ans_b(j)];

            if hasRT
                thisRT = double(rt_b(j));
                stim_data(stimid).responsetime = [stim_data(stimid).responsetime, thisRT];
                switch ans_b(j)
                    case HIT
                        stim_data(stimid).rt_hits   = [stim_data(stimid).rt_hits, thisRT];
                    case MISS
                        stim_data(stimid).rt_misses = [stim_data(stimid).rt_misses, thisRT];
                    case FA
                        stim_data(stimid).rt_fa     = [stim_data(stimid).rt_fa, thisRT];
                    case CR
                        stim_data(stimid).rt_cr     = [stim_data(stimid).rt_cr, thisRT];
                end
            end
        end
    end
end

for i = 1:nStim
    stim_data(i).hits              = sum(stim_data(i).anstype == HIT);
    stim_data(i).misses            = sum(stim_data(i).anstype == MISS);
    stim_data(i).falsealarms       = sum(stim_data(i).anstype == FA);
    stim_data(i).correctrejections = sum(stim_data(i).anstype == CR);

    stim_data(i).hr  = stim_data(i).hits / (stim_data(i).hits + stim_data(i).misses);
    stim_data(i).mr  = stim_data(i).misses / (stim_data(i).hits + stim_data(i).misses);
    stim_data(i).far = stim_data(i).falsealarms / (stim_data(i).falsealarms + stim_data(i).correctrejections);
    stim_data(i).crr = stim_data(i).correctrejections / (stim_data(i).falsealarms + stim_data(i).correctrejections);

    stim_data(i).avg_rt        = mean(stim_data(i).responsetime);
    stim_data(i).avg_rt_hits   = mean(stim_data(i).rt_hits);
    stim_data(i).avg_rt_misses = mean(stim_data(i).rt_misses);
    stim_data(i).avg_rt_fa     = mean(stim_data(i).rt_fa);
    stim_data(i).avg_rt_cr     = mean(stim_data(i).rt_cr);
end
end