% Diagnostic: R1 geometric vertex vs dual-pricing vertex on the 16 shared instances.
ids = strtrim(splitlines(fileread('ids.txt'))); ids = ids(~cellfun(@isempty,ids));
fid = fopen('diag_results.csv','w');
fprintf(fid,'instance,status,loops,geo_steps,differs_material,differs_any,median_angle_deg,steps_corral_full,steps_master_support_full,differs_material_when_master_full\n');
for k = 1:numel(ids)
    clearvars -except ids fid k
    id = ids{k}; load([id '.mat']); time_limit = 300; %#ok<NASGU>
    try
        out = evalc('LP_Interior_Approach'); %#ok<NASGU>
        D = diag_log;
        full = D(:,4) >= D(:,3);
        fprintf(fid,'%s,%s,%d,%d,%d,%d,%.3g,%d,%d,%d\n', id, fix_status, loop, size(D,1), sum(D(:,5)), sum(D(:,7)), median(D(:,6)), sum(D(:,2) >= D(:,3)), sum(full), sum(D(full,5)));
    catch e
        fprintf(fid,'%s,error: %s\n', id, strrep(e.message, ',', ';'));
    end
end
fclose(fid); type diag_results.csv
