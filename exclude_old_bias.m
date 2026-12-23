function [ps_data_out, info] = exclude_old_bias(ps_data_in, mode)
%EXCLUDE_OLD_BIAS Remove participants (or blocks) showing an "old"-response bias.
%
%   [ps_data_out, info] = EXCLUDE_OLD_BIAS(ps_data_in) removes every
%   participant whose number of false alarms is greater than or equal to
%   their number of hits (nFA >= nHit), counted across both accepted
%   test blocks.
%
%   [ps_data_out, info] = EXCLUDE_OLD_BIAS(ps_data_in, 'block') instead
%   applies the criterion separately to each of the two blocks: a block
%   with nFA >= nHit is de-accepted (accept1/accept2 set to 0) so that it
%   is skipped by every downstream loop, and a participant is dropped
%   entirely only if both of their blocks fail.
%
%   INPUT
%     ps_data_in : the trial-level participant struct array (e.g.
%                  data_av.data), with fields accept1/accept2,
%                  answertype1/answertype2.
%     mode       : 'participant' (default) or 'block'.
%
%   OUTPUT
%     ps_data_out : filtered participant struct array.
%     info        : struct with nBefore, nAfter, nExcluded, excludedIdx,
%                   nHit/nFA per participant (before filtering), and, in
%                   block mode, nBlocksDropped.
%
%   Answer-type codes follow the rest of the pipeline:
%     1 = hit, 2 = miss, 3 = false alarm, 4 = correct rejection
%     (any other value, e.g. 5 = no response, is ignored).

if nargin < 2 || isempty(mode)
    mode = 'participant';
end

HIT = 1;
FA  = 3;

n = numel(ps_data_in);

nHit       = zeros(n,1);   % hits across accepted blocks
nFA        = zeros(n,1);   % false alarms across accepted blocks
nHit_block = zeros(n,2);   % per-block counts
nFA_block  = zeros(n,2);

for i = 1:n
    for b = 1:2
        acceptField = sprintf('accept%d', b);
        ansField    = sprintf('answertype%d', b);

        if ps_data_in(i).(acceptField) == 1
            ans_b = ps_data_in(i).(ansField);
            nHit_block(i,b) = sum(ans_b == HIT);
            nFA_block(i,b)  = sum(ans_b == FA);
        end
    end
    nHit(i) = sum(nHit_block(i,:));
    nFA(i)  = sum(nFA_block(i,:));
end

info = struct();
info.nBefore = n;
info.nHit    = nHit;
info.nFA     = nFA;
info.mode    = mode;

switch lower(mode)

    case 'participant'
        % Drop the whole participant when FAs >= hits overall.
        isBiased = (nFA >= nHit);

        ps_data_out       = ps_data_in(~isBiased);
        info.excludedIdx  = find(isBiased);
        info.nExcluded    = sum(isBiased);
        info.nAfter       = numel(ps_data_out);
        info.nBlocksDropped = 0;

    case 'block'
        % De-accept individual biased blocks; drop the participant only
        % if neither block survives.
        ps_data_out     = ps_data_in;
        nBlocksDropped  = 0;

        for i = 1:n
            for b = 1:2
                acceptField = sprintf('accept%d', b);
                if ps_data_out(i).(acceptField) == 1 && ...
                        nFA_block(i,b) >= nHit_block(i,b)
                    ps_data_out(i).(acceptField) = 0;
                    nBlocksDropped = nBlocksDropped + 1;
                end
            end
        end

        stillHasData = arrayfun(@(s) (s.accept1 == 1) || (s.accept2 == 1), ps_data_out);

        info.excludedIdx    = find(~stillHasData);
        info.nExcluded      = sum(~stillHasData);
        info.nBlocksDropped = nBlocksDropped;

        ps_data_out = ps_data_out(stillHasData);
        info.nAfter = numel(ps_data_out);

    otherwise
        error('exclude_old_bias:badMode', ...
            'mode must be ''participant'' or ''block''.');
end
end