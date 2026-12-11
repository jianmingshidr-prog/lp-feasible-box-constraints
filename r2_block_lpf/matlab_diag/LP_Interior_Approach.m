% 
% matA =[
%         2 1 1 4;
%         1 3 2 6;
%         1 3 5 2
%       ]; 
% 
% vecB =[1.2;1.5;2.0];
% 
% vecC =[3;5;2;1];
% 
% vecL = [ 0; 0; 0;0];
% 
% vecU = [10;10;10;10];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%線形計画問題のサイズを指定
% m = 10;     % 制約の数（行数）
% n = 50;   % 変数の数（列数）
% 
% matA        = 100*rand(m, n);
% 
% x_feasible  = rand(n, 1);
% 
% vecB        = matA * x_feasible;
% 
% vecC        = rand(n, 1);
% 
% vecL        =   zeros(n, 1);      
% vecU        =    ones(n, 1);  

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    % % --- 問題生成 ---
    % n=10; %次元数を制御するパラメータ
    % 
    % [A1, b1, c] = generateKleeMinty(n);  % 通常の制約 Ax <= b
    % 
    % % --- 上限制約: x_i <= u_i を追加 ---
    % u = 5.^(1:n)';               
    % A2 = eye(n);                 
    % b2 = u;
    % 
    % % すべてまとめる
    % matA = [A1, A2];           % 合体した制約行列
    % vecB = b1;                 % 合体した右辺
    % vecC = [c; zeros(n, 1)];
    % vecL = zeros(1, 2*n);
    % vecU = 3.^(1:2*n);
    % 
    % matA
    % vecB
    % vecC
    % vecL
    % vecU
    %
    
% ==== Dec 11 2026 DIAGNOSTIC COPY of the fixed R1 script: logs, per geometric step, whether the R1 vertex
% equals the dual-pricing vertex of the restricted master over the current corral (no change to the iterates).
% FIX1 report c'x of the unscaled point: the 0.01 scaling of the lifted points is undone (scaleS)
% FIX2 singular/ill-conditioned KKT systems: lsqminnorm fallback instead of linsolve (solveKKT)
% FIX3 ratio test: standard Wolfe set {i: affine_i < weight_i}; theta = 1 if the set is empty
% FIX4 weights: keep only positive weights and renormalise (no negative weights)
% FIX5 dim (initial Wolfe phase cap) defined here if absent
% FIX6 200-loop cap replaced by a tolerance stop, a 300 s CPU limit and a 1e6-loop cap
% FIX7 relative stopping test; FIX8 vertices tracked so x, Ax-b and bounds can be checked
% FIX9 the initial phase can return an affinely dependent corral (33 points in R^6 on one test);
%      then aff(S) contains 0, Vk = 0 and the stopping test fires at loop 1 with a wrong value.
%      The corral is reduced to affinely independent points (same convex combination point).
if ~exist('dim','var'), dim = 10*length(vecC); end
if ~exist('time_limit','var'), time_limit = 300; end
scaleS = 0.01;
fix_status = 'running';
    eps1 = 10^-16;
    eps2 = 10^-16;

    t1=cputime;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

[alpha0,vecHatX]= calcScalarAlpha0(vecC,vecL,vecU);

barA = [matA;vecC'];

barB = [vecB;alpha0];

% zonotope = barA * [ 00 00 00 00 10 10 10 10;
%                     00 00 10 10 00 00 10 10;
%                     00 10 00 10 00 10 00 10;
%                   ] - [vecB;alpha0];

%Step1
[S,weight,Xv] = calcInitialVecBarB0(barA,matA,vecL,vecU,vecHatX,vecB,alpha0,eps1,dim);

disp("初期点")
S = scaleS*S;
[S, Xv, weight] = reduceAffine(S, Xv, weight);   % FIX9 affinely independent corral after the initial phase

S * weight

    MaxCount =  1000000;
    
    old = zeros(length(vecU),1);

    old_sol = 1;
    Pall = Xv; best_cur = -inf; stall = 0; n_safeguard = 0;   % FIX11 full pool for the safeguard
    
    diag_log = zeros(0,7);
    for loop =1:MaxCount
        if cputime - t1 > time_limit, fix_status = 'time_limit'; break; end

%Step2
    %Step2-1 : 方程式の行列Aを生成
                        eqaMatA = calcMatA(S);
                        %disp(eqaMatA);
    %Step2-2 : 方程式のベクトルbを生成
                        eqaVecB = calcMatB(S);
                        %disp(eqaVecB);
    %Step2-3 : 方程式の解を求める
    
                        affineWeight = solveKKT(eqaMatA, eqaVecB);
                        affineWeight = affineWeight(2:length(affineWeight)); 
    %Step2-4 : Vkを構成する
                        Vk = S * affineWeight;

%Step3 : 内積を最も小さくする点の計算
                        [~,vecHatX]= calcMinDot2(Vk,barA,vecU,vecL,barB,vecC);
                        hatZk = scaleS*(barA *vecHatX - barB);

                        new = vecHatX;
                        % DIAG: dual-pricing vertex of the restricted master over the corral Xv
                        try
                            Xc = Xv; nc = size(Xc,2);
                            optsD = optimoptions('linprog','Display','none','Algorithm','dual-simplex');
                            [wD,~,exD,~,lamD] = linprog(-(vecC'*Xc)', [], [], [matA*Xc; ones(1,nc)], [vecB;1], zeros(nc,1), [], optsD);
                            if exD == 1
                                best = []; bestviol = inf;
                                for sgn = [1 -1]
                                    piD = sgn*lamD.eqlin(1:end-1); alD = sgn*lamD.eqlin(end);
                                    viol = max((vecC - matA'*piD)'*Xc - alD);
                                    if viol < bestviol, bestviol = viol; best = piD; end
                                end
                                dD = vecC - matA'*best; xD = vecL; xD(dD > 0) = vecU(dD > 0);
                                mat = abs(dD) > 1e-9*(1+max(abs(dD)));
                                gvec = -Vk; dvec = [-best; 1];
                                ang = acosd(min(1, abs(gvec'*dvec)/(norm(gvec)*norm(dvec)+1e-300)));
                                diag_log(end+1,:) = [loop, size(S,2), size(matA,1)+1, sum(wD > 1e-11), any(vecHatX(mat) ~= xD(mat)), ang, any(vecHatX ~= xD)]; %#ok<AGROW>
                            end
                        catch
                        end

%Step4 : 停止条件の判定
                        % FIX10 certified stop: the R1 test |Vk'z - Vk'Vk| < tol also fires when Vk = 0
                        % (aff(S) contains the origin), which gave wrong values. Stop only when the dual
                        % bound of pi = -Vk(1:m)/Vk(end) closes the gap; otherwise call the safeguard.
                        x_cur = Xv * weight; cur = vecC' * x_cur;
                        stopCondition = false;
                        if Vk(end) < -1e-14 * (1 + norm(Vk))
                            piV = -Vk(1:end-1) / Vk(end); dV = vecC - matA' * piV;
                            upV = piV' * vecB + sum(max(dV .* vecL, dV .* vecU));
                            stopCondition = (upV - cur <= 1e-9 * (1 + abs(cur)));
                        end
                        if cur > best_cur + 1e-12 * (1 + abs(cur)), best_cur = cur; stall = 0; else, stall = stall + 1; end
                        isDup = any(all(abs(Xv - vecHatX) == 0, 1)) || any(all(abs(Pall - vecHatX) == 0, 1));
                        if ~stopCondition && (conditon2(Vk,hatZk,eps2) || stall >= 20 || isDup)
                            % FIX11 full-pool dual safeguard (as in the paper's Algorithm 2)
                            n_safeguard = n_safeguard + 1;
                            [Xv, weight, Pall, sg_done] = safeguardStep(Pall, matA, vecB, vecC, vecL, vecU);
                            S = scaleS * (barA * Xv - [vecB; alpha0]);
                            stall = 0; best_cur = vecC' * (Xv * weight);
                            if sg_done
                                stopCondition = true;
                            else
                                continue;
                            end
                        end
                        
                         temp    = S * weight / scaleS + [vecB;alpha0];
                         new_sol = temp(end);
    
                        disp("変化量 " + (new_sol-old_sol) );
                        disp("最適性の値 " + (dot( Vk , hatZk ) - dot( Vk , Vk )) );
                        
                        if ( stopCondition )
                            disp(" ")
                            sol = [matA * (Xv * weight); vecC' * (Xv * weight)];
                            fix_status = 'converged';
                            disp(" LP-feasible algorithm optimal value = " + sol(end))
                            disp(" The number of loops is "+ loop +" solutions. ")
                            
                            break;
                        end
                           
%Step5 : 直線上の最小ノルム点を計算
                        S       = [S,hatZk];
                        Xv      = [Xv,vecHatX];
                        if ~any(all(Pall == vecHatX, 1)), Pall = [Pall, vecHatX]; end
                        weight  = [weight;0];

                        %S

                        len = size(S,2)+1+size(matA,1);
                            %コーラルの列の長さ＋１＋(ゾノトープの次元−１)

                        eqaMatA = zeros(len);
                        eqaVecB = zeros(len, 1 );

                        for i = 1 : size(S,2)
                                    for j = 1 :size(S,2)
                                        eqaMatA( i , j ) = dot( S(:,i) , S(:,j) );
                                    end
                        end

                        for i = 1 : size(S,2)
                                     eqaMatA( size(S,2)+1 , i ) = 1;
                                     eqaMatA( i,size(S,2)+1   ) = 1;

                        end

                        for i = 1 : size(S,2)
                                    for j = 1 : (size(S,1)-1)
                                        eqaMatA( size(S,2)+1+j ,i ) = S(j,i);
                                        eqaMatA( i ,size(S,2)+1+j ) = S(j,i);
                                    end
                        end

                        eqaVecB(size(S,2)+1)=1;

                        affineWeight = solveKKT(eqaMatA, eqaVecB);
                        affineWeight = affineWeight(1:size(S,2));
%Step7
                %Step7-1 : POSの計算 
                    positive_indices = affineWeight < weight - 10^-12;   % FIX3
                   
                %Step7-2 : thetaの計算 
                    %分子
                    denom = weight(positive_indices) - affineWeight(positive_indices);
                    %分母
                    numer = weight(positive_indices);
                    %theta
                    if isempty(numer), theta = 1; else, theta = min(1, min(numer./denom)); end  % FIX3
                
                    temp    = S * weight / scaleS + [vecB;alpha0];
                    old_sol = temp(end);

                %Step7-3 : weightの置き換え 
                    weight = (1-theta)*weight + theta * affineWeight;

                %Step7-4 : weightの要素で０以上の要素を持つ箇所を抽出 
                    keepIndex = find( weight >  10^-12);   % FIX4
                
                %Step7-5 : weightの要素の削除，
                    weight = weight(keepIndex);
                
                %Step7-6 : corralの要素の削除，
                    S = S(:,keepIndex);
                    Xv = Xv(:,keepIndex);
                    weight = weight / sum(weight);   % FIX4
                    if size(S,2) > size(S,1)+1, [S, Xv, weight] = reduceAffine(S, Xv, weight); end   % FIX9
    end
    if strcmp(fix_status,'running'), fix_status = 'loop_cap'; end
    x_final = Xv * weight;   % FIX8 primal point of the final convex combination

    % 線形計画問題を単体法で解く
  
    t2=cputime;

    disp(" cpu time " + (t2-t1) );

    [x, fval] = linprog(-vecC, [], [], matA, vecB, vecL, vecU);

    fprintf('linorpg optimal value = = %.4f\n', -fval);  % maximize に戻す


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%　Step0 alpha0の計算
function [alpha0,vecHatX] = calcScalarAlpha0(c,l,u)
    
    vecHatX = zeros(length(l),1);

    for i = 1:length(c)  
       if c(i) > 0
            vecHatX(i) =  u(i); 
       else
            vecHatX(i) =  l(i); 
       end
    end

    alpha0 = c'*vecHatX;

end

%　Step0 初期点の計算
    function [S,weight,Xv] = calcInitialVecBarB0(barA,A,l,u,vecHatX,b,alpha0,eps1,dim)
    
      weight = 1;
      S      =  barA*vecHatX - [b;alpha0];
      Xv     =  vecHatX;
      T      =     A*vecHatX -  b;
      X_k    =     A*vecHatX -  b;
    
    for mainLoop =1:dim
            %Step1-1 : 現在のcorralとweightで現在の点を構成する．
                X_k = T * weight;
                %disp(X_k);
        
            %Step1-2 : 現在のX_kに対して最も内積が小さい点を選択する．
                [minDotXk,vecHatXk]= calcMinDot(X_k,A,l,u,b);
                %disp(minDotXk);
        
            %Step1-3 : 停止条件の判定
                stopCondition = conditon(X_k,minDotXk,eps1);
                %disp(stopCondition);
                if ( stopCondition)
                    break; 
                end
    
            %Step1-4 : corralをweightの更新
                T       = [ T , minDotXk];
                S       = [ S , barA*vecHatXk - [b;alpha0]];
                Xv      = [ Xv , vecHatXk ];
                weight  = [ weight ; 0  ];

             for subLoop =1:10000
                    %Step2-1 : 方程式の行列Aを生成
                        eqaMatA = calcMatA(T);
                        %disp(eqaMatA);
            
                    %Step2-2 : 方程式のベクトルbを生成
                        eqaVecB = calcMatB(T);
                        %disp(eqaVecB);
            
                    %Step2-3 : 方程式の計算 
                        affineWeight = solveKKT(eqaMatA, eqaVecB);
                        affineWeight = affineWeight(2:length(affineWeight)); 
                        positive_indices = find(affineWeight > eps1);
                        
                        %disp(affineWeight);
            
                        if ( length(positive_indices) == length(affineWeight) )
                           weight = affineWeight;
                           break; % ここでループを中断
                        end

                    %Step3-1 : POSの計算 
                        positive_indices = affineWeight < weight - eps1;   % FIX3
                       
                    %Step3-2 : thetaの計算 
                        %分子
                        denom = weight(positive_indices) - affineWeight(positive_indices);
                        %分母
                        numer = weight(positive_indices);
                        %theta
                        if isempty(numer), theta = 1; else, theta = min(1, min(numer./denom)); end  % FIX3
                    
                    %Step3-3 : weightの置き換え 
                        weight = (1-theta)*weight + theta * affineWeight;
                    
                    %Step3-4 : weightの要素で０以上の要素を持つ箇所を抽出 
                        keepIndex = find( weight > eps1 );
                    
                    %Step3-5 : weightの要素の削除，
                        weight = weight(keepIndex);
                    
                    %Step3-6 : corralの要素の削除，
                        T = T(:,keepIndex);
                        S = S(:,keepIndex);
                        Xv = Xv(:,keepIndex);
                        weight = weight / sum(weight);   % FIX4
             end
    end

    end

    %Step1-2 : 現在のX_kに対して最も内積が小さい点を選択する．
    function [minDotXk,vecHatXk] = calcMinDot(X_k,A,l,u,b)
            vecHatXk = zeros(length(l),1);
            temp     = X_k'*A;
            for i = 1:length(temp)  
                 if temp(i) > 0
                      vecHatXk(i) =  l(i); 
                 else
                      vecHatXk(i) =  u(i); 
                 end
            end
            minDotXk = A*vecHatXk - b;
    end

    %Step1-3 : 停止条件の判定
    function stopCondition = conditon(X_k,minDotXk,eps1)
           if( dot( X_k , minDotXk ) > dot( X_k , X_k ) - eps1 )
                stopCondition = true;
           else
                stopCondition = false;
           end
    end

    %Step2-1 方程式の行列Aを生成
    function matA = calcMatA(corral)
        [~, len] = size(corral);
        matA = zeros( len+1 , len+1 );
        for i = 2 : len+1
            matA(1,i)=1;
            matA(i,1)=1;
        end
        for i = 1 : len
            for j = 1 : len
                matA( i+1 , j+1 ) = dot( corral(:,i) , corral(:,j) );
            end
        end
    end

    %Step2-2 方程式のベクトルbを生成
    function vecB = calcMatB(corral)
        [~, len] = size(corral);
        vecB = zeros( len+1 , 1 );
        vecB(1) = 1;
    end

    function [hatZk,vecHatXk] = calcMinDot2(Vk,barA,u,l,barB,vecC)
        vecHatXk = zeros(length(l),1);

        temp = Vk' * barA;

        for i = 1:length(temp)  
                 if temp(i) > 0
                      vecHatXk(i) =  l(i); 
                 else
                      vecHatXk(i) =  u(i); 
                 end
        end
            hatZk = barA * vecHatXk - barB;
    end
    
    % function [hatZk,vecHatXk] = calcMinDot2(Vk,barA,u,l,barB,vecC)
    % vecHatXk = zeros(length(l),1);
    % 
    % for i = 1:length(vecC)
    %     if vecC(i) > 0
    %         vecHatXk(i) =  l(i);
    %     else
    %         vecHatXk(i) =  u(i);
    %     end
    % end
    % 
    % hatZk = barA * vecHatXk - barB;
    % 
    % for i = 1:length(vecC)
    %     if( abs( dot( Vk , hatZk ) - dot( Vk , Vk ) ) < 10^-10 )
    %         break;
    %     else
    %         [~, idx] = kth_largest(vecC, i);
    %         if vecC(idx) > 0
    %             vecHatXk(idx) =  l(idx);
    %         else
    %             vecHatXk(idx) =  u(idx);
    %         end
    %     end
    % end
    % 
    % hatZk = barA * vecHatXk - barB;
    % 
    % end

    %Step1-3 : 停止条件の判定
    function stopCondition = conditon2( Vk , minDotXk ,eps2)


           if( abs ( dot( Vk , minDotXk ) - dot( Vk , Vk ) ) < 10^-8 * (1 + dot( Vk , Vk )) )   % FIX7
                stopCondition = true;
           else
                stopCondition = false;
           end
    end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


function [A, b, c] = generateKleeMinty(n)
    A = zeros(n, n);
    b = zeros(n, 1);
    c = zeros(n, 1);
    for i = 1:n
        for j = 1:i
            if j == i
                A(i,j) = 1;
            else
                A(i,j) = 2^(i - j + 1);
            end
        end
        b(i) = 5^i;
        c(i) = 2^(n - i);
    end
end


function [val, idx] = kth_largest(c, i)
%KTH_LARGEST  ベクトル c の「i 番目に大きい要素」を取り出す．
%
% 入力:
%   c : ベクトル（行でも列でも可）
%   i : 1,2,...,numel(c)
%
% 出力:
%   val : i 番目に大きい値
%   idx : その値が c の何番目の要素か（元の添字）
%
% 注意:
% - 同じ値が複数ある場合，その中で最初に現れた添字を返す．

    if ~isvector(c)
        error('c must be a vector.');
    end
    n = numel(c);
    if ~(isscalar(i) && i == floor(i) && 1 <= i && i <= n)
        error('i must be an integer in [1, numel(c)].');
    end

    c = c(:);                         % 列ベクトル化
    [cs, order] = sort(c, 'descend'); % 大きい順
    val = cs(i);
    idx = order(i);
end

function x = solveKKT(M, b)   % FIX2
    if rcond(M) < 1e-14
        x = lsqminnorm(M, b);
    else
        x = M \ b;
    end
    if ~all(isfinite(x)), x = lsqminnorm(M, b); end
end

function [S, Xv, w] = reduceAffine(S, Xv, w)   % FIX9 Caratheodory reduction keeping S*w
    while true
        N = null([S; ones(1, size(S,2))]);
        if isempty(N), break; end
        h = N(:,1);
        if ~any(h > 1e-12), h = -h; end
        pos = h > 1e-12;
        theta = min(w(pos) ./ h(pos));
        w = w - theta*h;
        keep = w > 1e-12;
        S = S(:,keep); Xv = Xv(:,keep); w = w(keep); w = w / sum(w);
    end
end

function [Xv, w, P, done] = safeguardStep(P, A, b, c, l, u)   % FIX11
% Restricted master over the full pool P (max c'P lam, A P lam = b, 1'lam = 1, lam >= 0).
% Any multiplier y gives the valid bound y'b + max_box (c - A'y)'x; add the pricing vertex
% until the master value increases or the bound certifies optimality.
    opts = optimoptions('linprog','Display','none','Algorithm','dual-simplex');
    m = size(A,1); gam_old = -inf; done = false;
    while true
        nP = size(P,2);
        [lam,~,flag,~,lmb] = linprog(-(c'*P)', [], [], [A*P; ones(1,nP)], [b; 1], zeros(nP,1), [], opts);
        if flag ~= 1, error('safeguard master failed'); end
        gam = c' * (P * lam);
        % MATLAB convention: y = lambda.eqlin(1:m) satisfies c'p - y'A p - alpha <= 0 on the pool;
        % the sign is checked, and the pricing vertex comes from the dual-feasible multiplier.
        y = lmb.eqlin(1:m); al = lmb.eqlin(end);
        rc = (c'*P)' - (A*P)'*y - al;
        if max(rc) > 1e-7 * (1 + max(abs(c'*P))), y = -y; end
        d = c - A' * y;
        v = l; v(d > 0) = u(d > 0);
        best = y' * b + d' * v;
        keep = lam > 1e-12; Xv = P(:, keep); w = lam(keep) / sum(lam(keep));
        if best - gam <= 1e-9 * (1 + abs(gam)), done = true; return; end
        if gam > gam_old + 1e-12 * (1 + abs(gam)) && isfinite(gam_old), return; end
        if any(all(P == v, 1)), error('safeguard repeated column: gap %.3g neq %d m %d nP %d', best-gam, numel(lmb.eqlin), m, nP); end
        P = [P, v]; gam_old = max(gam_old, gam);
        if ~isfinite(gam_old), gam_old = gam; end
    end
end
