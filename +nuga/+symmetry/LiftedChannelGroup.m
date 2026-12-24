classdef LiftedChannelGroup < nuga.symmetry.SymmetryGroup
    %LIFTEDCHANNELGROUP A channel group that acts in the same way on every sample of a signal.
    %   g = nuga.symmetry.LiftedChannelGroup(channelGroup, period) acts on the vector x(:) of an
    %   N x T signal by kron(eye(T), g).
    %
    %   See also nuga.symmetry.Groups.channelAndTime.

    properties (SetAccess = private)
        ChannelGroup    % the group on the N channels
        Period          % number T of samples
    end

    methods
        function obj = LiftedChannelGroup(channelGroup, period)
            %LIFTEDCHANNELGROUP LiftedChannelGroup(channelGroup, period).
            obj.ChannelGroup = channelGroup;
            obj.Period = period;
            obj.Dimension = period * channelGroup.Dimension;
            obj.Name = sprintf('%s lifted to signals (T = %d)', channelGroup.Name, period);
            obj.Generators = cellfun(@(X) kron(eye(period), X), channelGroup.Generators, 'UniformOutput', false);
        end

        function P = average(obj, A)
            %AVERAGE The channel average of each N x N block, for each page of A.
            n = obj.ChannelGroup.Dimension;
            T = obj.Period;
            K = size(A, 3);
            blocks = reshape(permute(reshape(A, n, T, n, T, K), [1, 3, 2, 4, 5]), n, n, T * T * K);
            blocks = reshape(obj.ChannelGroup.average(blocks), n, n, T, T, K);
            P = reshape(permute(blocks, [1, 3, 2, 4, 5]), n * T, n * T, K);
        end
    end
end
