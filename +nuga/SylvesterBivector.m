classdef SylvesterBivector < nuga.QuadraticBivector
    %SYLVESTERBIVECTOR A bivector of a Sylvester quadratic space (M = Q*diag(s*eta)*Q').
    %   Port of nuga.bivectors.sylvester.SylvesterBivector: the blades come from the base
    %   canonical bivector T*C*T' (T = diag(sqrt(s))*Q'), mapped back with T^-1.
    %   decomposeToBlades (and its aliases) return a 1 x k cell array of weighted 2-blades.

    properties (Hidden, Transient, SetAccess = protected)
        BladesCache = []   % [] until computed, then a (possibly empty) cell array
    end

    methods
        function obj = SylvesterBivector(varargin)
            %SYLVESTERBIVECTOR Bivector of a Sylvester space from a (nearly) skew coefficient matrix.
            obj@nuga.QuadraticBivector(varargin{:});
        end

        function out = decomposeToBlades(obj)
            %DECOMPOSETOBLADES Blades of the base canonical bivector mapped back to this space (cached; cell array).
            if ~iscell(obj.BladesCache)
                obj.BladesCache = obj.computeBlades();
            end
            out = obj.BladesCache;
        end

        function out = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES Alias of decomposeToBlades.
            out = obj.decomposeToBlades();
        end

        function out = getCommutingSubspaces(obj)
            %GETCOMMUTINGSUBSPACES Alias of decomposeToBlades.
            out = obj.decomposeToBlades();
        end
    end

    methods (Hidden)
        function invalidateCaches(obj)
            %INVALIDATECACHES Also drop the cached blades.
            invalidateCaches@nuga.QuadraticBivector(obj);
            obj.BladesCache = [];
        end

        function b = toBaseBivector(obj)
            %TOBASEBIVECTOR The bivector T*C*T' of the base canonical space.
            sp = obj.BaseSpace;
            b = sp.BaseMetricSpace.bivectorFromCoefficientsMatrix(sp.mapBivectorToBaseSpace(obj.CoefficientsMatrix));
        end

        function blades = computeBlades(obj)
            %COMPUTEBLADES Base canonical blades with their bases mapped back by T^-1 (cell array).
            sp = obj.BaseSpace;
            baseBlades = obj.toBaseBivector().decomposeToBlades();
            blades = cell(1, numel(baseBlades));
            for i = 1:numel(baseBlades)
                baseBlade = baseBlades{i};
                basis = sp.mapColumnVectorsFromBaseSpace(baseBlade.BasisMatrix);
                blades{i} = sp.subspace(basis, baseBlade.Weight, false);
            end
        end
    end
end
