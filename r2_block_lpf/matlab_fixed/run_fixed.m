% Run original and fixed R1 scripts on the shared instances; write a CSV.
ids = strtrim(splitlines(fileread('ids.txt'))); ids = ids(~cellfun(@isempty,ids));
fid = fopen('fixed_results.csv','w');
fprintf(fid,'instance,code,status,iterations,value,ref,rel_err,eq_residual,bound_violation,cpu_s\n');
for k = 1:numel(ids)
    id = ids{k};
    for wcode = {'orig_newton','fixed_newton','orig_interior','fixed_interior'}
        r = run_one(id, wcode{1});
        fprintf(fid,'%s,%s,%s,%d,%.12g,%.12g,%.3g,%.3g,%.3g,%.3f\n', id, wcode{1}, r.status, r.iter, r.value, r.ref, r.relerr, r.eq, r.bv, r.cpu);
        fprintf('%s %s %s it=%d val=%.10g ref=%.10g relerr=%.3g eq=%.3g cpu=%.2f\n', id, wcode{1}, r.status, r.iter, r.value, r.ref, r.relerr, r.eq, r.cpu);
    end
end
fclose(fid);

function r = run_one(id, code)
    load([id '.mat']);
    opts = optimoptions('linprog','Display','none','Algorithm','dual-simplex');
    r.ref = vecC'*linprog(-vecC,[],[],matA,vecB,vecL,vecU,opts);
    r.status = 'error'; r.iter = -1; r.value = NaN; r.eq = NaN; r.bv = NaN; r.cpu = NaN;
    origdir = fullfile('..','matlab_original');  % folder holding the unmodified R1 scripts (not distributed here)
    try
        switch code
            case 'orig_newton'
                out = evalc('run(fullfile(origdir,''LP_Newton_with_Wolfe_Approach.m''))');
                tok = regexp(out,'Iterate : (\d+)','tokens');
                if isempty(tok), r.status = 'not_converged_10_newton_steps'; r.cpu = cputime - tStart; else
                    r.status = 'converged'; r.iter = str2double(tok{1}{1}); r.cpu = tEnd - tStart; end
                r.value = alphak;
            case 'fixed_newton'
                time_limit = 300; %#ok<NASGU>
                out = evalc('LP_Newton_with_Wolfe_Approach');
                tok = regexp(out,'Iterate : (\d+)','tokens'); if isempty(tok), r.iter = -1; else, r.iter = str2double(tok{1}{1}); end
                r.status = fix_status; r.value = alphak;
                if exist('tEnd','var'), r.cpu = tEnd - tStart; else, r.cpu = cputime - tStart; end
            case 'orig_interior'
                dim = 10000; %#ok<NASGU>
                out = evalc('run(fullfile(origdir,''LP_Interior_Approach.m''))');
                r.iter = loop; r.cpu = t2 - t1;
                if exist('sol','var'), r.status = 'stopped_by_test'; r.value = sol(end); else, r.status = 'loop_cap_200'; end
            case 'fixed_interior'
                time_limit = 300; %#ok<NASGU>
                out = evalc('LP_Interior_Approach');
                r.status = sprintf('%s(safeguards=%d)', fix_status, n_safeguard); r.iter = loop; r.cpu = t2 - t1;
                r.value = vecC'*x_final;
                r.eq = norm(matA*x_final - vecB, inf)/(1+norm(vecB,inf));
                r.bv = max([0; vecL - x_final; x_final - vecU]);
        end
    catch e
        r.status = ['error: ' strrep(e.message, ',', ';')];
    end
    r.relerr = abs(r.value - r.ref)/(1+abs(r.ref));
end
