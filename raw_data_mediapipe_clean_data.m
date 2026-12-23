%% Hannah Guo, 01/03/2024

% measure gesture scale, direction, velocity, acceleration, and density using data extracted from Mediapipe

% for each frame within each video, we extracted x, y, z coordinates and visibility for each of the following world landmarks

% world coordinates (WorldLandmarks):
% x, y, and z: Real-world 3-dimensional coordinates in meters, with the midpoint of the hips as the origin.
% visibility: The likelihood of the landmark being visible within the image.

% we focus on 15 and 16 (left and right wrists)
    % https://developers.google.com/mediapipe/solutions/vision/pose_landmarker/python 
        % The output contains the following world coordinates (WorldLandmarks):
            % x, y, and z: Real-world 3-dimensional coordinates in meters, with the midpoint of the hips as the origin.
            % visibility: The likelihood of the landmark being visible within the image.
        % landmarks:
            % 11 - left shoulder 
            % 12 - right shoulder 
            % 13 - left elbow 
            % 14 - right elbow 
            % 15 - left wrist 
            % 16 - right wrist 
            % 17 - left pinky 
            % 18 - right pinky 
            % 19 - left index 
            % 20 - right index 
            % 21 - left thumb 
            % 22 - right thumb


close all;
clear all;

data = readtable('raw_data_mediapipe.csv');
data(:,14:17) = [];
data.Properties.VariableNames = {'frameID','x15','y15','z15','v15','x16','y16','z16','v16','actor_id','temp','stim_id','frame_id'};

%% this part for all landmarks
% data.Properties.VariableNames = {'frameID','x11','y11','z11','v11','x12','y12','z12','v12','x13','y13','z13','v13',...
%     'x14','y14','z14','v14','x15','y15','z15','v15','x16','y16','z16','v16','x17','y17','z17','v17','x18','y18','z18','v18',...
%     'x19','y19','z19','v19','x20','y20','z20','v20','x21','y21','z21','v21','x22','y22','z22','v22'};

% delete duplicate rows
% delete = [];
% for i = 2:height(data)
%     for j = 1:(height(data)-1)
%         if data.frameID(i) == data.frameID(i)
%             delete = [delete, i];
%         end
%     end
% end
% data(delete,:) = [];

%% extract data for every 10 frames (29 frames/stim)
data1 = [];
missingframe = [];
for actorid = 1:20
    data_actor = data(data.actor_id == actorid,:);
    for stimid = 1:18
        data_actor_stim = data_actor(data_actor.stim_id == stimid,:);
        for frameid = 10:10:290
            ind = find(data_actor_stim.frame_id == frameid);
            framidtemp = frameid;
            while isempty(ind)
                missingframe = [missingframe; actorid,stimid,frameid];
                framidtemp = framidtemp + 1;
                ind = find(data_actor_stim.frame_id == framidtemp);
            end
            data1 = [data1;data_actor_stim(ind(1),:)];
        end
    end
end

%% check missing frame, if no adjacent frame, average the last and the next 10s frame
% 10.11.150
ind1 = data1.actor_id == 10;
ind2 = data1.stim_id == 11;
ind3 = data1.frame_id == 160;
indsum = ind1 + ind2 + ind3;
ind = find(indsum == 3);
ind = ind(1);
data1(ind,2:end) = array2table((table2array(data1(ind-1,2:end)) + table2array(data1(ind+1,2:end)))/2);

% 10.15.260
ind1 = data1.actor_id == 10;
ind2 = data1.stim_id == 15;
ind3 = data1.frame_id == 270;
indsum = ind1 + ind2 + ind3;
ind = find(indsum == 3);
ind = ind(1);
data1(ind,2:end) = array2table((table2array(data1(ind-1,2:end)) + table2array(data1(ind+1,2:end)))/2);

% 16.8.240
ind1 = data1.actor_id == 16;
ind2 = data1.stim_id == 8;
ind3 = data1.frame_id == 250;
indsum = ind1 + ind2 + ind3;
ind = find(indsum == 3);
ind = ind(1);
data1(ind,2:end) = array2table((table2array(data1(ind-1,2:end)) + table2array(data1(ind+1,2:end)))/2);

% 18.16.40
ind1 = data1.actor_id == 18;
ind2 = data1.stim_id == 16;
ind3 = data1.frame_id == 50;
indsum = ind1 + ind2 + ind3;
ind = find(indsum == 3);
ind = ind(1);
data1(ind,2:end) = array2table((table2array(data1(ind-1,2:end)) + table2array(data1(ind+1,2:end)))/2);

%% format data table before calculating forms
data1(:,1) = [];
data1(:,10) = [];
data1 = [data1(:,9:11),data1(:,1:8)];

%% 
fields = {'actorid','stimid','stimdata','m_array','sd_array'};
% fields = {'actorid','stimid','stimdata','m_array','sd_array',...
%     'scale_overall','scale_second','scale_second_m','scale_second_sd',...
%     'track_length_frame','track_length_frame_m','track_length_frame_sd',...
%     'track_length_second','track_length_second_m','track_length_second_sd',...
%     'hand_distance_frame','hand_distance_frame_m','hand_distance_frame_sd',...
%     'hand_distance_second','hand_distance_second_m','hand_distance_second_sd',...
%     'magnitude_frame','magnitude_frame_m','magnitude_frame_sd',...
%     'magnitude_second','magnitude_second_m','magnitude_second_sd',...
%     'magnitude_net'};
c = cell(length(fields),1);
data2 = cell2struct(c,fields);

for actor_ind = 1:20
    data_actor = data1(data1.actor_id == actor_ind,:);
    for stim = 1:18
        stim_ind = 18*(actor_ind-1)+stim;
        data2(stim_ind).actorid = actor_ind;
        data2(stim_ind).stimid = stim;
        
        data_actor_stim = data_actor(data_actor.stim_id == stim, :);
        data_actor_stim = sortrows(data_actor_stim,3); % make frame_id ascending 
        data2(stim_ind).stimdata = data_actor_stim; 

        % X Y Z V (mean sd)
        data2(stim_ind).m_array = array2table(mean(table2array(data_actor_stim(:,4:11)),1));
        data2(stim_ind).m_array.Properties.VariableNames = {'LM_x_l_m','LM_y_l_m','LM_z_l_m','LM_v_l_m','LM_x_r_m','LM_y_r_m','LM_z_r_m','LM_v_r_m'};
        data2(stim_ind).sd_array = array2table(std(table2array(data_actor_stim(:,4:11)),1));
        data2(stim_ind).sd_array.Properties.VariableNames = {'LM_x_l_sd','LM_y_l_sd','LM_z_l_sd','LM_v_l_sd','LM_x_r_sd','LM_y_r_sd','LM_z_r_sd','LM_v_r_sd'};

        % SCALE OF MOVEMENT
        % overall scale of movement (max-min)
        l_x_scale = max(data_actor_stim.x15) - min(data_actor_stim.x15);
        l_y_scale = max(data_actor_stim.y15) - min(data_actor_stim.y15);
        l_z_scale = max(data_actor_stim.z15) - min(data_actor_stim.z15);
        r_x_scale = max(data_actor_stim.x16) - min(data_actor_stim.x16);
        r_y_scale = max(data_actor_stim.y16) - min(data_actor_stim.y16);
        r_z_scale = max(data_actor_stim.z16) - min(data_actor_stim.z16);
        lr_x_scale = max(data_actor_stim.x15) - min(data_actor_stim.x16);
        lr_y_scale = max([data_actor_stim.y15;data_actor_stim.y16]) - min([data_actor_stim.y15;data_actor_stim.y16]);
        lr_z_scale = max([data_actor_stim.z15;data_actor_stim.z16]) - min([data_actor_stim.z15;data_actor_stim.z16]);
        data2(stim_ind).scale_overall = array2table([l_x_scale,l_y_scale,l_z_scale,r_x_scale,r_y_scale,r_z_scale,lr_x_scale,lr_y_scale,lr_z_scale]);
        data2(stim_ind).scale_overall.Properties.VariableNames = {'SC_x_l','SC_y_l','SC_z_l','SC_x_r','SC_y_r','SC_z_r','SC_x_lr','SC_y_lr','SC_z_lr'};

        % second-level scale of movement (x y z, mean and sd)
        scale_second_temp = []; % 10x9
        for second = 1:10
            if second < 10
                data_actor_stim_second = data_actor_stim([3*(second-1)+1 , 3*second],:);
            elseif second == 10
                data_actor_stim_second = data_actor_stim([28,29],:);
            end
            scale_second_temp(second,1) = max(data_actor_stim_second.x15) - min(data_actor_stim_second.x15);
            scale_second_temp(second,2) = max(data_actor_stim_second.y15) - min(data_actor_stim_second.y15);
            scale_second_temp(second,3) = max(data_actor_stim_second.z15) - min(data_actor_stim_second.z15);
            scale_second_temp(second,4) = max(data_actor_stim_second.x16) - min(data_actor_stim_second.x16);
            scale_second_temp(second,5) = max(data_actor_stim_second.y16) - min(data_actor_stim_second.y16);
            scale_second_temp(second,6) = max(data_actor_stim_second.z16) - min(data_actor_stim_second.z16);
            scale_second_temp(second,7) = max(data_actor_stim_second.x15) - min(data_actor_stim_second.x16);
            scale_second_temp(second,8) = max([data_actor_stim_second.y15;data_actor_stim_second.y16]) - min([data_actor_stim_second.y15;data_actor_stim_second.y16]);
            scale_second_temp(second,9) = max([data_actor_stim_second.z15;data_actor_stim_second.z16]) - min([data_actor_stim_second.z15;data_actor_stim_second.z16]);
        end
        data2(stim_ind).scale_second = array2table(scale_second_temp);
        data2(stim_ind).scale_second.Properties.VariableNames = {'SCs_x_l','SCs_y_l','SCs_z_l','SCs_x_r','SCs_y_r','SCs_z_r','SCs_x_lr','SCs_y_lr','SCs_z_lr'};
        data2(stim_ind).scale_second_m = array2table(mean(scale_second_temp,1));
        data2(stim_ind).scale_second_m.Properties.VariableNames = {'SCs_x_l_m','SCs_y_l_m','SCs_z_l_m','SCs_x_r_m','SCs_y_r_m','SCs_z_r_m','SCs_x_lr_m','SCs_y_lr_m','SCs_z_lr_m'};
        data2(stim_ind).scale_second_sd = array2table(std(scale_second_temp,1));
        data2(stim_ind).scale_second_sd.Properties.VariableNames = {'SCs_x_l_sd','SCs_y_l_sd','SCs_z_l_sd','SCs_x_r_sd','SCs_y_r_sd','SCs_z_r_sd','SCs_x_lr_sd','SCs_y_lr_sd','SCs_z_lr_sd'};

        % TRACK LENGTH 
        % track length: from last frame to this frame
        frametrack = zeros(28,18); % record track length of each/both hands from last to the current frame
        for frame = 1:28
            last_frame = data_actor_stim(frame,:);
            curr_frame = data_actor_stim(frame+1,:);

            frametrack(frame,1:3) = table2array(curr_frame(1,1:3)); % actor_id,stim_id,frame_id
            frametrack(frame,4:6) = abs(table2array(curr_frame(1,4:6)) - table2array(last_frame(1,4:6))); % left x y z distance from last frame
            frametrack(frame,7) = sqrt(sum(frametrack(frame,4:6).^2)); % left overall distance from last frame
            frametrack(frame,8:10) = abs(table2array(curr_frame(1,8:10)) - table2array(last_frame(1,8:10))); % right x y z distance from last frame
            frametrack(frame,11) = sqrt(sum(frametrack(frame,8:10).^2)); % right overall distance from last frame
            frametrack(frame,12:15) = sum(frametrack(frame,4:7) + frametrack(frame,8:11)); % left + right change in distance
            frametrack(frame,16) = sqrt(sum(frametrack(frame,4:5).^2)); % left overall distance from last frame on the xy plane
            frametrack(frame,17) = sqrt(sum(frametrack(frame,8:9).^2)); % right overall distance from last frame on the xy plane
            frametrack(frame,18) = sqrt(sum(frametrack(frame,12:13).^2)); % right overall distance from last frame on the xy plane
        end
        data2(stim_ind).track_length_frame = array2table(frametrack);
        data2(stim_ind).track_length_frame.Properties.VariableNames = {'actor_id','stim_id','frame_id','TLf_x_l','TLf_y_l','TL_z_l','TLf_overall_l','TLf_x_r','TLf_y_r','TLf_z_r','TLf_overall_r','TLf_x_lr','TLf_y_lr','TLf_z_lr','TLf_overall_lr','TLf_xy_l','TLf_xy_r','TLf_xy_lr'};
        data2(stim_ind).track_length_frame_m = array2table(mean(frametrack(:,4:end),1));
        data2(stim_ind).track_length_frame_m.Properties.VariableNames = {'TLf_x_l_m','TLf_y_l_m','TL_z_l_m','TLf_overall_l_m','TLf_x_r_m','TLf_y_r_m','TLf_z_r_m','TLf_overall_r_m','TLf_x_lr_m','TLf_y_lr_m','TLf_z_lr_m','TLf_overall_lr_m','TLf_xy_l_m','TLf_xy_r_m','TLf_xy_lr_m'};
        data2(stim_ind).track_length_frame_sd = array2table(std(frametrack(:,4:end),1));
        data2(stim_ind).track_length_frame_sd.Properties.VariableNames = {'TLf_x_l_sd','TLf_y_l_sd','TL_z_l_sd','TLf_overall_l_sd','TLf_x_r_sd','TLf_y_r_sd','TLf_z_r_sd','TLf_overall_r_sd','TLf_x_lr_sd','TLf_y_lr_sd','TLf_z_lr_sd','TLf_overall_lr_sd','TLf_xy_l_sd','TLf_xy_r_sd','TLf_xy_lr_sd'};
        
        % track length w/i each second
        secondtrack = zeros(10,15);
        for second = 1:10
            if second == 1
                secondtrack(second,:) = sum(frametrack(1:2,4:end),1);
            elseif second == 10
                secondtrack(second,:) = sum(frametrack(27:28,4:end),1);
            else 
                secondtrack(second,:) = sum(frametrack((2+3*(second-2)+1):(2+3*(second-2)+3),4:end),1);
            end
        end
        data2(stim_ind).track_length_second = array2table(secondtrack);
        data2(stim_ind).track_length_second.Properties.VariableNames = {'TLs_x_l','TLs_y_l','TLs_z_l','TLs_overall_l','TLs_x_r','TLs_y_r','TLs_z_r','TLs_overall_r','TLs_x_lr','TLs_y_lr','TLs_z_lr','TLs_overall_lr','TLs_xy_l','TLs_xy_r','TLs_xy_lr'};
        data2(stim_ind).track_length_second_m = array2table(mean(secondtrack,1));
        data2(stim_ind).track_length_second_m.Properties.VariableNames = {'TLs_x_l_m','TLs_y_l_m','TLs_z_l_m','TLs_overall_l_m','TLs_x_r_m','TLs_y_r_m','TLs_z_r_m','TLs_overall_r_m','TLs_x_lr_m','TLs_y_lr_m','TLs_z_lr_m','TLs_overall_lr_m','TLs_xy_l_m','TLs_xy_r_m','TLs_xy_lr_m'};
        data2(stim_ind).track_length_second_sd = array2table(std(secondtrack,1));
        data2(stim_ind).track_length_second_sd.Properties.VariableNames = {'TLs_x_l_sd','TLs_y_l_sd','TLs_z_l_sd','TLs_overall_l_sd','TLs_x_r_sd','TLs_y_r_sd','TLs_z_r_sd','TLs_overall_r_sd','TLs_x_lr_sd','TLs_y_lr_sd','TLs_z_lr_sd','TLs_overall_lr_sd','TLs_xy_l_sd','TLs_xy_r_sd','TLs_xy_lr_sd'};
        
        % total track length
        totaltrack = sum(frametrack(:,4:end),1);
        data2(stim_ind).track_length_total = array2table(totaltrack);
        data2(stim_ind).track_length_total.Properties.VariableNames = {'TL_x_l','TL_y_l','TL_z_l','TL_overall_l','TL_x_r','TL_y_r','TL_z_r','TL_overall_r','TL_x_lr','TL_y_lr','TL_z_lr','TL_overall_lr','TL_xy_l','TL_xy_r','TL_xy_lr'};

        % DISTANCE BW 2 HANDS
        % distance bw hands at each frame
        framedistance = zeros(29,7); % record distance between both hands from last to the current frame
        for frame = 1:29
            curr_frame = data_actor_stim(frame,:);
            framedistance(frame,1:3) = table2array(curr_frame(1,1:3)); % actor_id,stim_id,frame_id
            framedistance(frame,4:6) = abs(table2array(curr_frame(1,4:6)) - table2array(curr_frame(1,8:10))); % distance bw 2 hands in x y z axes
            framedistance(frame,7) = sqrt(sum(framedistance(frame,4:6).^2)); % overall distance bw 2 hands
        end
        data2(stim_ind).hand_distance_frame = array2table(framedistance);
        data2(stim_ind).hand_distance_frame.Properties.VariableNames = {'actor_id','stim_id','frame_id','DSf_x_lr','DSf_y_lr','DSf_z_lr','DSf_overall_lr'};
        data2(stim_ind).hand_distance_frame_m = array2table(mean(framedistance(:,4:7),1));
        data2(stim_ind).hand_distance_frame_m.Properties.VariableNames = {'DSf_x_lr_m','DSf_y_lr_m','DSf_z_lr_m','DSf_overall_lr_m'};
        data2(stim_ind).hand_distance_frame_sd = array2table(std(framedistance(:,4:7),1));
        data2(stim_ind).hand_distance_frame_sd.Properties.VariableNames = {'DSf_x_lr_sd','DSf_y_lr_sd','DSf_z_lr_sd','DSf_overall_lr_sd'};

        % distance bw hands at each second
        seconddistance = zeros(10,4);
        for second = 1:10
            if second < 10
                seconddistance(second,:) = mean(framedistance((3*(second-1)+1):(3*second),4:7),1);
            elseif second == 10
                seconddistance(second,:) = mean(framedistance(28:29,4:7),1);
            end
        end
        data2(stim_ind).hand_distance_second = array2table(seconddistance);
        data2(stim_ind).hand_distance_second.Properties.VariableNames = {'DSs_x_lr','DSs_y_lr','DSs_z_lr','DSs_overall_lr'};
        data2(stim_ind).hand_distance_second_m = array2table(mean(seconddistance,1));
        data2(stim_ind).hand_distance_second_m.Properties.VariableNames = {'DSs_x_lr_m','DSs_y_lr_m','DSs_z_lr_m','DSs_overall_lr_m'};
        data2(stim_ind).hand_distance_second_sd = array2table(std(seconddistance,1));
        data2(stim_ind).hand_distance_second_sd.Properties.VariableNames = {'DSs_x_lr_sd','DSs_y_lr_sd','DSs_z_lr_sd','DSs_overall_lr_sd'};

        % MAGNITUDE (track length doesn't consider sign)
        % magnitude from the last to this frame: see data2(stim_ind).track_length_frame (above)
        magframe = zeros(28,12);
        for frame = 1:28
            last_frame = table2array(data_actor_stim(frame,:));
            curr_frame = table2array(data_actor_stim(frame+1,:));

            magframe(frame,1:3) = curr_frame(1,1:3);
            magframe(frame,4:6) = curr_frame(1,4:6) - last_frame(1,4:6);
            magframe(frame,7:9) = curr_frame(1,4:6) - last_frame(1,8:10);
            magframe(frame,10:12) = magframe(frame,4:6) + magframe(frame,7:9);
        end
        data2(stim_ind).magnitude_frame = array2table(magframe);
        data2(stim_ind).magnitude_frame.Properties.VariableNames = {'actor_id','stim_id','frame_id','MGf_x_l','MGf_y_l','MGf_z_l','MGf_x_r','MGf_y_r','MGf_z_r','MGf_x_lr','MGf_y_lr','MGf_z_lr'};
        data2(stim_ind).magnitude_frame_m = array2table(mean(magframe(:,4:end),1));
        data2(stim_ind).magnitude_frame_m.Properties.VariableNames = {'MGf_x_l_m','MGf_y_l_m','MGf_z_l_m','MGf_x_r_m','MGf_y_r_m','MGf_z_r_m','MGf_x_lr_m','MGf_y_lr_m','MGf_z_lr_m'};
        data2(stim_ind).magnitude_frame_sd = array2table(std(magframe(:,4:end),1));
        data2(stim_ind).magnitude_frame_sd.Properties.VariableNames = {'MGf_x_l_sd','MGf_y_l_sd','MGf_z_l_sd','MGf_x_r_sd','MGf_y_r_sd','MGf_z_r_sd','MGf_x_lr_sd','MGf_y_lr_sd','MGf_z_lr_sd'};

        % magnitude per second
        magsecond = zeros(10,15);
        for second = 1:10
            if second == 1
                magsecond(second,1:9) = sum(magframe(1:2,4:end),1);
            elseif second == 10
                magsecond(second,1:9) = sum(magframe(27:28,4:end),1);
            else
                magsecond(second,1:9) = sum(magframe((2+3*(second-2)+1):(2+3*(second-2)+3),4:end),1);
            end
            magsecond(second,10) = sqrt(sum(magsecond(second,1:3).^2)); % left magnitude xyz
            magsecond(second,11) = sqrt(sum(magsecond(second,1:2).^2)); % left magnitude xy
            magsecond(second,12) = sqrt(sum(magsecond(second,4:6).^2)); % right magnitude xyz
            magsecond(second,13) = sqrt(sum(magsecond(second,4:5).^2)); % right magnitude xy
            magsecond(second,14) = sqrt(sum(magsecond(second,7:9).^2)); % lr magnitude xyz
            magsecond(second,15) = sqrt(sum(magsecond(second,7:8).^2)); % lr magnitude xy
        end
        data2(stim_ind).magnitude_second = array2table(magsecond);
        data2(stim_ind).magnitude_second.Properties.VariableNames = {'MGs_x_l','MGs_y_l','MGs_z_l','MGs_x_r','MGs_y_r','MGs_z_r','MGs_x_lr','MGs_y_lr','MGs_z_lr',...
            'MGs_xyz_l_magnitude','MGs_xy_l_magnitude','MGs_xyz_r_magnitude','MGs_xy_r_magnitude','MGs_xyz_lr_magnitude','MGs_xy_lr_magnitude'};
        data2(stim_ind).magnitude_second_m = array2table(mean(magsecond,1));
        data2(stim_ind).magnitude_second_m.Properties.VariableNames = {'MGs_x_l_m','MGs_y_l_m','MGs_z_l_m','MGs_x_r_m','MGs_y_r_m','MGs_z_r_m','MGs_x_lr_m','MGs_y_lr_m','MGs_z_lr_m',...
            'MGs_xyz_l_magnitude_m','MGs_xy_l_magnitude_m','MGs_xyz_r_magnitude_m','MGs_xy_r_magnitude_m','MGs_xyz_lr_magnitude_m','MGs_xy_lr_magnitude_m'};
        data2(stim_ind).magnitude_second_sd = array2table(std(magsecond,1));
        data2(stim_ind).magnitude_second_sd.Properties.VariableNames = {'MGs_x_l_sd','MGs_y_l_sd','MGs_z_l_sd','MGs_x_r_sd','MGs_y_r_sd','MGs_z_r_sd','MGs_x_lr_sd','MGs_y_lr_sd','MGs_z_lr_sd',...
            'MGs_xyz_l_magnitude_sd','MGs_xy_l_magnitude_sd','MGs_xyz_r_magnitude_sd','MGs_xy_r_magnitude_sd','MGs_xyz_lr_magnitude_sd','MGs_xy_lr_magnitude_sd'};
        
        % net magnitude
        magnet(1,1:9) = sum(magframe(:,4:end),1);
        magnet(1,10) = sqrt(sum(magnet(1,1:3).^2)); % left magnitude xyz
        magnet(1,11) = sqrt(sum(magnet(1,1:2).^2)); % left magnitude xy
        magnet(1,12) = sqrt(sum(magnet(1,4:6).^2)); % right magnitude xyz
        magnet(1,13) = sqrt(sum(magnet(1,4:5).^2)); % right magnitude xy
        magnet(1,14) = sqrt(sum(magnet(1,7:9).^2)); % lr magnitude xyz
        magnet(1,15) = sqrt(sum(magnet(1,7:8).^2)); % lr magnitude xy
        data2(stim_ind).magnitude_net = array2table(magnet);
        data2(stim_ind).magnitude_net.Properties.VariableNames = {'MG_x_l','MG_y_l','MG_z_l','MG_x_r','MG_y_r','MG_z_r','MG_x_lr','MG_y_lr','MG_z_lr',...
            'MG_xyz_l_magnitude','MG_xy_l_magnitude','MG_xyz_r_magnitude','MG_xy_r_magnitude','MG_xyz_lr_magnitude','MG_xy_lr_magnitude'};

        

% NET DIRECTION (0-360 degrees)
        % net direction at frame level
        directionframe = zeros(28,3);
        for frame = 1:28
            % adjust (-pi/2, pi/2) radius to (0, 360) degrees
            y = magframe(frame,5); 
            x = magframe(frame,4);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionframe(frame,1) = a;

            % do the same thing
            y = magframe(frame,8); 
            x = magframe(frame,7);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionframe(frame,2) = a;

            % do the same thing
            y = magframe(frame,11); 
            x = magframe(frame,10);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionframe(frame,3) = a;
        end
        data2(stim_ind).direction_frame = array2table(directionframe);
        data2(stim_ind).direction_frame.Properties.VariableNames = {'DRf_xy_l','DRf_xy_r','DRf_xy_lr'};
        data2(stim_ind).direction_frame_m = array2table(mean(directionframe,1));
        data2(stim_ind).direction_frame_m.Properties.VariableNames = {'DRf_xy_l_m','DRf_xy_r_m','DRf_xy_lr_m'};
        data2(stim_ind).direction_frame_sd = array2table(std(directionframe,1));
        data2(stim_ind).direction_frame_sd.Properties.VariableNames = {'DRf_xy_l_sd','DRf_xy_r_sd','DRf_xy_lr_sd'};

        % net direction at second level
        directionsecond = zeros(10,3);
        for second = 1:10
            % adjust (-pi/2, pi/2) radius to (0, 360) degrees
            y = magsecond(second,2); 
            x = magsecond(second,1);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionsecond(second,1) = a;

            % do the same thing
            y = magsecond(second,5); 
            x = magsecond(second,4);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionsecond(second,2) = a;

            % do the same thing
            y = magsecond(second,8); 
            x = magsecond(second,7);
            if x > 0 && y > 0
                a = rad2deg(atan(y/x));
            elseif x < 0 && y > 0 % second quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x < 0 && y < 0 % third quadrant
                a = rad2deg(atan(y/x)) + 180;
            elseif x > 0 && y < 0 % fourth quadrant
                a = rad2deg(atan(y/x)) + 360;
            end
            directionsecond(second,3) = a;
        end
        data2(stim_ind).direction_second = array2table(directionsecond);
        data2(stim_ind).direction_second.Properties.VariableNames = {'DRs_xy_l','DRs_xy_r','DRs_xy_lr'};
        data2(stim_ind).direction_second_m = array2table(mean(directionsecond,1));
        data2(stim_ind).direction_second_m.Properties.VariableNames = {'DRs_xy_l_m','DRs_xy_r_m','DRs_xy_lr_m'};
        data2(stim_ind).direction_second_sd = array2table(std(directionsecond,1));
        data2(stim_ind).direction_second_sd.Properties.VariableNames = {'DRs_xy_l_sd','DRs_xy_r_sd','DRs_xy_lr_sd'};

        % net direction overall
        directionnet = zeros(1,3);
        % adjust (-pi/2, pi/2) radius to (0, 360) degrees
        y = magnet(1,2); 
        x = magnet(1,1);
        if x > 0 && y > 0
            a = rad2deg(atan(y/x));
        elseif x < 0 && y > 0 % second quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x < 0 && y < 0 % third quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x > 0 && y < 0 % fourth quadrant
            a = rad2deg(atan(y/x)) + 360;
        end
        directionnet(1,1) = a;

        % do the same thing
        y = magnet(1,5); 
        x = magnet(1,4);
        if x > 0 && y > 0
            a = rad2deg(atan(y/x));
        elseif x < 0 && y > 0 % second quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x < 0 && y < 0 % third quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x > 0 && y < 0 % fourth quadrant
            a = rad2deg(atan(y/x)) + 360;
        end
        directionnet(1,2) = a;

        % do the same thing
        y = magnet(1,8); 
        x = magnet(1,7);
        if x > 0 && y > 0
            a = rad2deg(atan(y/x));
        elseif x < 0 && y > 0 % second quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x < 0 && y < 0 % third quadrant
            a = rad2deg(atan(y/x)) + 180;
        elseif x > 0 && y < 0 % fourth quadrant
            a = rad2deg(atan(y/x)) + 360;
        end
        directionnet(1,3) = a;
        
        data2(stim_ind).direction_net = array2table(directionnet);
        data2(stim_ind).direction_net.Properties.VariableNames = {'DR_xy_l','DR_xy_r','DR_xy_lr'};

        % SPEED
        % speed at every second
        speedsecond = secondtrack(:,:);
        speedsecond(1,:) = speedsecond(1,:)./(2/3);
        speedsecond(10,:) = speedsecond(10,:)./(2/3);
        data2(stim_ind).speed_second = array2table(speedsecond);
        data2(stim_ind).speed_second.Properties.VariableNames = {'SPs_x_l','SPs_y_l','SPs_z_l','SPs_xyz_l',...
            'SPs_x_r','SPs_y_r','SPs_z_r','SPs_xyz_r','SPs_x_lr','SPs_y_lr','SPs_z_lr','SPs_xyz_lr','SPs_xy_l','SPs_xy_r','SPs_xy_lr'};
        data2(stim_ind).speed_second_m = array2table(mean(speedsecond));
        data2(stim_ind).speed_second_m.Properties.VariableNames = {'SPs_x_l_m','SPs_y_l_m','SPs_z_l_m','SPs_xyz_l_m',...
            'SPs_x_r_m','SPs_y_r_m','SPs_z_r_m','SPs_xyz_r_m','SPs_x_lr_m','SPs_y_lr_m','SPs_z_lr_m','SPs_xyz_lr_m','SPs_xy_l_m','SPs_xy_r_m','SPs_xy_lr_m'};
        data2(stim_ind).speed_second_sd = array2table(std(speedsecond));
        data2(stim_ind).speed_second_sd.Properties.VariableNames = {'SPs_x_l_sd','SPs_y_l_sd','SPs_z_l_sd','SPs_xyz_l_sd',...
            'SPs_x_r_sd','SPs_y_r_sd','SPs_z_r_sd','SPs_xyz_r_sd','SPs_x_lr_sd','SPs_y_lr_sd','SPs_z_lr_sd','SPs_xyz_lr_sd','SPs_xy_l_sd','SPs_xy_r_sd','SPs_xy_lr_sd'};
        
        % overall speed
        speedoverall = totaltrack(:,:)./(280/30);
        data2(stim_ind).speed_overall = array2table(speedoverall);
        data2(stim_ind).speed_overall.Properties.VariableNames = {'SP_x_l','SP_y_l','SP_z_l','SP_xyz_l',...
            'SP_x_r','SP_y_r','SP_z_r','SP_xyz_r','SP_x_lr','SP_y_lr','SP_z_lr','SP_xyz_lr','SP_xy_l','SP_xy_r','SP_xy_lr'};

        % ACCELERATION (change in speed / change in time (1s))
        % acceleration between seconds
        accsecond = zeros(9,15);
        for second = 1:9
            last_speed = speedsecond(second,:);
            curr_speed = speedsecond(second+1,:);

            accsecond(second,:) = curr_speed - last_speed;
        end
        data2(stim_ind).acceleration_second = array2table(accsecond);
        data2(stim_ind).acceleration_second.Properties.VariableNames = {'ACCs_x_l','ACCs_y_l','ACCs_z_l','ACCs_xyz_l',...
            'ACCs_x_r','ACCs_y_r','ACCs_z_r','ACCs_xyz_r','ACCs_x_lr','ACCs_y_lr','ACCs_z_lr','ACCs_xyz_lr','ACCs_xy_l','ACCs_xy_r','ACCs_xy_lr'};
        data2(stim_ind).acceleration_second_m = array2table(mean(accsecond));
        data2(stim_ind).acceleration_second_m.Properties.VariableNames = {'ACCs_x_l_m','ACCs_y_l_m','ACCs_z_l_m','ACCs_xyz_l_m',...
            'ACCs_x_r_m','ACCs_y_r_m','ACCs_z_r_m','ACCs_xyz_r_m','ACCs_x_lr_m','ACCs_y_lr_m','ACCs_z_lr_m','ACCs_xyz_lr_m','ACCs_xy_l_m','ACCs_xy_r_m','ACCs_xy_lr_m'};
        data2(stim_ind).acceleration_second_sd = array2table(std(accsecond));
        data2(stim_ind).acceleration_second_sd.Properties.VariableNames = {'ACCs_x_l_sd','ACCs_y_l_sd','ACCs_z_l_sd','ACCs_xyz_l_sd',...
            'ACCs_x_r_sd','ACCs_y_r_sd','ACCs_z_r_sd','ACCs_xyz_r_sd','ACCs_x_lr_sd','ACCs_y_lr_sd','ACCs_z_lr_sd','ACCs_xyz_lr_sd','ACCs_xy_l_sd','ACCs_xy_r_sd','ACCs_xy_lr_sd'};

        % HAND CORRELATION (to what extent the two hands move together)
        corrdata = zeros(1,6);
        [R,P] = corrcoef(data_actor_stim.x15,data_actor_stim.x16);
        corrdata(1,1) = R(1,2);
        corrdata(1,2) = P(1,2);
        [R,P] = corrcoef(data_actor_stim.y15,data_actor_stim.y16);
        corrdata(1,3) = R(1,2);
        corrdata(1,4) = P(1,2);
        [R,P] = corrcoef(data_actor_stim.z15,data_actor_stim.z16);
        corrdata(1,5) = R(1,2);
        corrdata(1,6) = P(1,2);
        data2(stim_ind).corr_bw_hands = array2table(corrdata);
        data2(stim_ind).corr_bw_hands.Properties.VariableNames = {'corr_x','corr_x_p','corr_y','corr_y_p','corr_z','corr_z_p'};

        % NET DIRECTION (-90 to 90 degrees -- diagnal)
        % net direction at frame level
        directionframe = zeros(28,3);
        for frame = 1:28
            directionframe(frame,1) = rad2deg(atan(magframe(frame,5)/magframe(frame,4)));
            directionframe(frame,2) = rad2deg(atan(magframe(frame,8)/magframe(frame,7)));
            directionframe(frame,3) = rad2deg(atan(magframe(frame,11)/magframe(frame,10)));
        end
        data2(stim_ind).direction_frame_diagnal = array2table(directionframe);
        data2(stim_ind).direction_frame_diagnal.Properties.VariableNames = {'DRf_xy_l_diagnal','DRf_xy_r_diagnal','DRf_xy_lr_diagnal'};
        data2(stim_ind).direction_frame_diagnal_m = array2table(mean(directionframe,1));
        data2(stim_ind).direction_frame_diagnal_m.Properties.VariableNames = {'DRf_xy_l_diagnal_m','DRf_xy_r_diagnal_m','DRf_xy_lr_diagnal_m'};
        data2(stim_ind).direction_frame_diagnal_sd = array2table(std(directionframe,1));
        data2(stim_ind).direction_frame_diagnal_sd.Properties.VariableNames = {'DRf_xy_l_diagnal_sd','DRf_xy_r_diagnal_sd','DRf_xy_lr_diagnal_sd'};

        % net direction at second level
        directionsecond = zeros(10,3);
        for second = 1:10
            directionsecond(second,1) = rad2deg(atan(magsecond(second,2)/magsecond(second,1)));
            directionsecond(second,2) = rad2deg(atan(magsecond(second,5)/magsecond(second,4)));
            directionsecond(second,3) = rad2deg(atan(magsecond(second,8)/magsecond(second,7)));
        end
        data2(stim_ind).direction_second_diagnal = array2table(directionsecond);
        data2(stim_ind).direction_second_diagnal.Properties.VariableNames = {'DRs_xy_l_diagnal','DRs_xy_r_diagnal','DRs_xy_lr_diagnal'};
        data2(stim_ind).direction_second_diagnal_m = array2table(mean(directionsecond,1));
        data2(stim_ind).direction_second_diagnal_m.Properties.VariableNames = {'DRs_xy_l_diagnal_m','DRs_xy_r_diagnal_m','DRs_xy_lr_diagnal_m'};
        data2(stim_ind).direction_second_diagnal_sd = array2table(std(directionsecond,1));
        data2(stim_ind).direction_second_diagnal_sd.Properties.VariableNames = {'DRs_xy_l_diagnal_sd','DRs_xy_r_diagnal_sd','DRs_xy_lr_diagnal_sd'};

        % net direction overall
        directionnet = zeros(1,3);
        directionnet(1,1) = rad2deg(atan(magnet(1,2)/magnet(1,1)));
        directionnet(1,2) = rad2deg(atan(magnet(1,5)/magnet(1,4)));
        directionnet(1,3) = rad2deg(atan(magnet(1,8)/magnet(1,7)));
        data2(stim_ind).direction_net_diagnal = array2table(directionnet);
        data2(stim_ind).direction_net_diagnal.Properties.VariableNames = {'DR_xy_l_diagnal','DR_xy_r_diagnal','DR_xy_lr_diagnal'};
    end
end



        

%% save data
matsavefile = ['data_mediapipe.mat'];
save(matsavefile,'data1','data2');



