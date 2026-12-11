% ==== Dec 10 2026 FIXED COPY of the R1 script (the original R1 script is not modified) ====
% FIXN1 Newton cap 10 -> 1000; FIXN2 relative stopping tests (as in the Python LP-Newton);
% FIXN3 ratio test guarded (theta = 1 if empty) and positive weights renormalised;
% FIXN4 lsqminnorm fallback for singular Gram/KKT systems; FIXN5 300 s CPU limit
if ~exist('time_limit','var'), time_limit = 300; end
fix_status = 'running';
tStart = cputime;

[alphak,vecHatX] = calcScalarAlpha0(vecC,vecL,vecU);          

vecHatIni = vecHatX;

barA = [matA;vecC'];

barB = [vecB;alphak];

corral  = barA * vecHatX - barB;
weight  = 1 ;
Xk      = barA * vecHatX - barB;

for i=1:1000
     if cputime - tStart > time_limit, fix_status = 'time_limit'; break; end
     for mainLoop =1:100000 
                Xk = corral * weight;

                if cputime - tStart > time_limit, break; end
                minDotXk = calcMinDot(Xk, barA, vecL, vecU, barB);
            
                stopCondition = conditon( Xk , minDotXk );
            
               if ( stopCondition )
                    break; 
                end
    
                corral = [ corral , minDotXk];
                weight = [ weight ; 0 ];
    
        for subLoop =1:100000    
                        equMatA = calcMatA(corral);
                        equVecB = calcMatB(corral);
            
                        affineWeight = solveKKT(equMatA, equVecB);
                        affineWeight = affineWeight(2:length(affineWeight)); 
                        positive_indices = find(affineWeight > 10^-10);
            
                         if ( length(positive_indices) == length(affineWeight) )
                            
                            weight = affineWeight;
                            break; 
                         end
    
                        positive_indices = affineWeight < weight - 10^-12;   % FIXN3
                       
                        denom = weight(positive_indices) - affineWeight(positive_indices);
                       
                        numer = weight(positive_indices);
                       
                        if isempty(numer), theta = 1; else, theta = min(1, min(numer./denom)); end
                    
                        weight = (1-theta)*weight + theta*affineWeight;
                    
                        keepIndex = find( weight > 10^-10 );
                    
                        weight = weight(keepIndex);
                    
                        corral = corral(:,keepIndex);
                        weight = weight / sum(weight);
            end
     end

     
     if( norm(Xk) <= 1e-8 * (1 + norm(barB, inf)) )   % FIXN2
        fix_status = 'converged';
        disp("Iterate : " + i + "　　　value : "+alphak);

        tEnd = cputime;

        disp(" cpu time " + (tEnd-tStart) );

        [x, fval] = linprog(-vecC, [], [], matA, vecB, vecL, vecU);
        fprintf('linorpg optimal value = = %.4f\n', -fval); 

        break;
     end

    alphak = alphak + Xk'*Xk / Xk(end);

    barB = [vecB;alphak];

   corral  = barA * vecHatIni - barB;
   weight  = 1 ;
   Xk      = barA * vecHatIni - barB;

   disp(i + " " +mainLoop +" "+norm(Xk))

end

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

function minDotXk = calcMinDot( Xk, barA, vecL, vecU, barB)
    temp = Xk' * barA;
    vecHatX = zeros(length(vecL),1);

    for i = 1:length(temp)
        if temp(i) > 0
            vecHatX(i) =  vecL(i);
        else
            vecHatX(i) =  vecU(i);
        end
    end

    minDotXk = barA * vecHatX - barB;
end

function stopCondition = conditon( X_k , minDotXk )
    if( dot( X_k , minDotXk ) > dot( X_k , X_k ) - 1e-10 * (1 + dot( X_k , X_k )) )   % FIXN2
        stopCondition = true;
    else
        stopCondition = false;
    end
end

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

function vecB = calcMatB(corral)
    [~, len] = size(corral);
    vecB = zeros( len+1 , 1 );
    vecB(1) = 1;
end


function x = solveKKT(M, b)   % FIXN4
    if rcond(M) < 1e-14
        x = lsqminnorm(M, b);
    else
        x = M \ b;
    end
    if ~all(isfinite(x)), x = lsqminnorm(M, b); end
end
